#!/usr/bin/env python3
"""Frozen Qwen2.5-0.5B: DFT-inspired discrete free-energy inference comparison.

This is a RESEARCH PROTOTYPE inspired by K-pairwise models of neural populations.
It is NOT Dario Amodei's LLM algorithm, and does NOT reproduce any undisclosed
OpenAI/Anthropic inference procedure.

Modes:
  base:         ordinary greedy next-token decoding
  pairwise:     original exact pairwise log-density-ratio correction
  noisy_pair:   exact evidence with noisy observed binary hidden states
  mf1_pair:     ONE self-consistent mean-field update for pairwise energy
  mf4_pair:     FOUR self-consistent mean-field updates
  grad1_pair:   ONE energy-reducing mobility-gradient step
  grad4_pair:   FOUR energy-reducing gradient steps
  noisy_k:      exact noisy evidence with fitted K-pairwise global potential
  mf1_k:        ONE self-consistent step including global potential
  grad1_k:      ONE mobility-gradient step including global potential
  mf1_weighted: one self-consistent step with learned weighted collective features

The exact evidence calculation enumerates all 2**features binary states. The
mean-field and gradient methods approximate a posterior over latent activation
patterns; their free energy is an ELBO derived from the SAME fitted MaxEnt models.
This is NOT a documented OpenAI/Anthropic inference technique.

Binary s is obtained by thresholding selected Qwen hidden dimensions. A separate
calibration subset learns collective directions; remaining calibration examples
fit the energy distributions. Exact partition functions use all 2**features states.

No Qwen weights are modified. We score top-k candidate next-token hidden states.
Negatives are artificially corrupted text, a known research limitation.

Requires: torch transformers datasets numpy scipy
"""

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize
from scipy.special import logsumexp


def gold_answer(answer):
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", answer)
    if m is None:
        raise ValueError('GSM8K answer missing final numeric #### field')
    return float(m.group(1).replace(',', ''))


def to_number(x):
    return str(int(x)) if float(x).is_integer() else str(x)


def clean_solution(text):
    text = re.sub(r'<<[^<>]*>>', '', text).strip()
    return re.sub(r'####\s*(-?[\d,]+(?:\.\d+)?)', r'Final answer: \1', text)


def corrupted_solution(text, rng):
    """Change an intermediate *or* final value without changing the prompt."""
    markers = list(re.finditer(r'<<[^<>]*?=(-?\d+(?:\.\d+)?)>>', text))
    delta = rng.choice([-11, -7, -3, 2, 5, 9])
    if markers and rng.random() < 0.6:
        match = rng.choice(markers)
        old = match.group(1)
        new = to_number(float(old) + delta)
        after = text[match.end():]
        # GSM8K repeats the computed number right after the <<expression>> marker.
        after2 = re.sub(r'^' + re.escape(old) + r'(?=\D|$)', new, after, count=1)
        if after2 != after:
            text = text[:match.end()] + after2
        else:
            text = re.sub(r'(####\s*)(-?[\d,]+(?:\.\d+)?)',
                          lambda m: m.group(1) + to_number(float(m.group(2).replace(',', '')) + delta),
                          text, count=1)
    else:
        text = re.sub(r'(####\s*)(-?[\d,]+(?:\.\d+)?)',
                      lambda m: m.group(1) + to_number(float(m.group(2).replace(',', '')) + delta),
                      text, count=1)
    return clean_solution(text)


def make_prompt(question, examples):
    instruction = ('Solve the word problem carefully and explain the steps. '
                   'Finish with exactly one line containing: Final answer: <number>\n\n')
    demonstrations = ''.join(
        f"Question: {e['question']}\nSolution: {clean_solution(e['answer'])}\n\n"
        for e in examples)
    return instruction + demonstrations + f'Question: {question}\nSolution:'


def parse_answer(text):
    """First numeric answer on the LAST explicit Final answer line.

    Unlike the old parser, this accepts 'Final answer: She will be 8 years old'.
    It does NOT fall back to arbitrary intermediate numbers in the reasoning.
    """
    lines = re.findall(r'(?im)^\s*Final\s+answer\s*:\s*([^\n]*)', text)
    if not lines:
        return None
    line = lines[-1]
    m = re.search(r'(?<![\w.])-?\$?\s*[\d,]+(?:\.\d+)?', line)
    if not m:
        return None
    v = m.group(0).replace('$', '').replace(',', '').strip()
    try:
        return float(v)
    except ValueError:
        return None


class Binarizer:
    def __init__(self, d):
        self.d = d
        self.dims = None
        self.thresholds = None

    def fit(self, good, bad):
        good, bad = np.asarray(good), np.asarray(bad)
        both = np.concatenate((good, bad), axis=0)
        effects = np.abs(good.mean(0) - bad.mean(0)) / (both.std(0) + 1e-3)
        self.dims = np.argsort(effects)[-self.d:]
        self.thresholds = np.median(both[:, self.dims], axis=0)
        return self

    def __call__(self, h):
        h = np.asarray(h)
        return (h[..., self.dims] > self.thresholds).astype(np.int64)


def binary_states(d):
    k = np.arange(2**d, dtype=np.uint32)
    return ((k[:, None] >> np.arange(d)) & 1).astype(np.int64)


def make_base(states):
    s = np.asarray(states, dtype=np.float64)
    d = s.shape[1]
    i, j = np.triu_indices(d, 1)
    return np.column_stack((s, s[:, i]*s[:, j]))


def learn_directions(good, bad, count=2):
    """Learn directions on calibration-only states, never on GSM8K test data.

    Direction 1: standardized good/bad mean contrast (Fisher-style).
    Direction 2: strongest good/bad covariance difference, orthogonal to #1.
    Further directions: principal components of pooled activations.
    These choices are heuristic; their quality is what the experiment tests.
    """
    a = np.asarray(good, dtype=float)
    b = np.asarray(bad, dtype=float)
    d = a.shape[1]
    pool = np.concatenate((a,b), axis=0)
    pooled_cov = np.cov(pool.T) + 0.15*np.eye(d)
    shift = a.mean(0)-b.mean(0)
    directions = []
    try:
        candidate = np.linalg.solve(pooled_cov, shift)
    except np.linalg.LinAlgError:
        candidate = shift

    c_good = np.cov(a.T)
    c_bad = np.cov(b.T)
    cov_difference = c_good - c_bad
    val, vec = np.linalg.eigh(cov_difference)
    order = np.argsort(np.abs(val))[::-1]
    eigpool, epool = np.linalg.eigh(pooled_cov)
    candidates = [candidate] + [vec[:,i] for i in order] + [epool[:,i] for i in np.argsort(eigpool)[::-1]]
    for v in candidates:
        w = v.astype(float).copy()
        for p in directions:
            w -= p * (p@w)
        nrm = np.linalg.norm(w)
        if nrm > 1e-8:
            w /= nrm
            if w[np.argmax(np.abs(w))] < 0:
                w = -w
            directions.append(w)
        if len(directions) == count:
            break
    if len(directions) < count:
        raise RuntimeError('Not enough independent collective directions')
    return np.array(directions)


class FeatureFamily:
    """Fixed sufficient statistics shared between good/bad exact MaxEnt fits."""
    def __init__(self, d, kind, directions=None):
        self.d = d
        self.kind = kind
        self.states = binary_states(d)
        self.base_all = make_base(self.states)
        self.base_dim = self.base_all.shape[1]
        self.B = np.column_stack((np.ones(len(self.states)), self.base_all))
        self.extra_dim = 0
        if kind == 'pairwise':
            self.extra_all = np.zeros((len(self.states), 0))
            self.global_basis = None
            self.residual_coef = None
            self.global_scale = None
            self.directions = None
        elif kind == 'kpairwise':
            # Exactly V(K), with gauge freedom against constant, K, K(K-1)/2 removed.
            k = np.arange(d+1, dtype=float)
            gauge = np.column_stack((np.ones(d+1), k, k*(k-1)/2))
            self.global_basis = null_space(gauge.T)
            self.extra_all = self.global_basis[self.states.sum(1)]
            self.residual_coef = None
            self.global_scale = None
            self.directions = None
        elif kind in ('weighted1', 'weightedmulti'):
            if directions is None or len(directions) < 1:
                raise ValueError('weighted inference requires learned directions')
            self.directions = np.asarray(directions, dtype=float)
            self.global_basis = None
            raw = self._weighted_raw(self.states)
            # Remove ALL exact field/pairwise components from nonlinear potentials.
            self.residual_coef = np.linalg.lstsq(self.B, raw, rcond=None)[0]
            residual = raw - self.B @ self.residual_coef
            self.global_scale = np.maximum(1e-8, residual.std(0))
            self.extra_all = residual / self.global_scale
        else:
            raise ValueError(kind)
        self.extra_dim = self.extra_all.shape[1]
        self.M = np.column_stack((self.base_all, self.extra_all))

    def _weighted_raw(self, states):
        s = np.asarray(states, dtype=float)
        # Normalize so every projection has variance 1 across uniform binary states.
        # s-0.5 rather than s allows odd/even nonlinearities to be distinguished.
        z = 2*(s - 0.5)@self.directions.T
        chunks = []
        for j in range(z.shape[1]):
            chunks.extend((z[:,j]**3, z[:,j]**4))
        return np.column_stack(chunks)

    def global_features(self, states):
        s = np.asarray(states, dtype=float).reshape(-1,self.d)
        if self.kind == 'pairwise':
            return np.zeros((len(s),0))
        if self.kind == 'kpairwise':
            return self.global_basis[s.sum(1).astype(int)]
        B = np.column_stack((np.ones(len(s)), make_base(s)))
        return (self._weighted_raw(s) - B@self.residual_coef)/self.global_scale

    def features(self, states):
        s = np.asarray(states).reshape(-1,self.d)
        return np.column_stack((make_base(s), self.global_features(s)))


class ExactMaxEnt:
    def __init__(self, family, regularization):
        self.family = family
        self.reg = regularization
        self.w = None
        self.logZ = None

    def fit(self, observations):
        target = self.family.features(observations).mean(0)
        M = self.family.M
        reg = self.reg

        def objective(w):
            scores = M@w
            lz = logsumexp(scores)
            p = np.exp(scores-lz)
            loss = float(lz-target@w + 0.5*reg*(w@w))
            grad = M.T@p - target + reg*w
            return loss, grad

        sol = minimize(objective, np.zeros(M.shape[1]), jac=True, method='L-BFGS-B',
                       options={'maxiter':300, 'ftol':1e-9})
        if not sol.success:
            print('  WARNING MaxEnt fit:',sol.message,flush=True)
        self.w = sol.x
        self.logZ = float(logsumexp(M@self.w))
        return self

    def log_prob(self, states):
        return self.family.features(states)@self.w-self.logZ


class LikelihoodEnergy:
    def __init__(self, family, reg):
        self.family = family
        self.good = ExactMaxEnt(family,reg)
        self.bad = ExactMaxEnt(family,reg)
        self.scale = 1.0

    def fit(self, good, bad):
        self.good.fit(good)
        self.bad.fit(bad)
        sample = np.concatenate((good,bad),axis=0)
        self.scale = max(1.,float(np.std(self.raw(sample))))
        return self

    def raw(self, s):
        return self.good.log_prob(s)-self.bad.log_prob(s)

    def score(self, s):
        return self.raw(s)/self.scale

    def global_score(self, s):
        if not self.family.extra_dim:
            return np.zeros(len(np.asarray(s).reshape(-1,self.family.d)))
        extra = self.family.global_features(s)
        return extra @ (self.good.w[self.family.base_dim:]-self.bad.w[self.family.base_dim:])/self.scale


def collect_hidden(model, tokenizer, calibration, examples, rng, device):
    import torch
    positive, negative = [], []
    for i, item in enumerate(calibration,1):
        prompt_ids = tokenizer(make_prompt(item['question'],examples),
                               return_tensors='pt',add_special_tokens=False).input_ids.to(device)
        variants = [(positive,clean_solution(item['answer'])),
                    (negative,corrupted_solution(item['answer'],rng))]
        for destination, solution in variants:
            completion_ids = tokenizer(' '+solution+'\n', return_tensors='pt',
                                       add_special_tokens=False).input_ids.to(device)
            ids = torch.cat((prompt_ids,completion_ids),dim=1)
            with torch.inference_mode():
                output = model(ids,output_hidden_states=True,use_cache=False,return_dict=True)
            h = output.hidden_states[-1][0,prompt_ids.shape[1]:].float().cpu().numpy()
            if len(h):
                selected = np.unique(np.linspace(0,len(h)-1,8).astype(int))
                destination.extend(h[selected])
        if i%10==0 or i==len(calibration):
            print(f'  calibration {i}/{len(calibration)}',flush=True)
    return np.asarray(positive),np.asarray(negative)



# ---- Discrete DFT / mean-field inference on the binary hidden-state features ----
# The fitted class-conditional MaxEnt models have exact log p_y(z) for all
# z in {0,1}^d, with d <= 10. We view the observed thresholded activations s
# as noisy observations of latent z through a symmetric bit-flip channel.
#
# F_y(q; s) = sum_i [q_i log(q_i)+(1-q_i)log(1-q_i)]
#             - E_{z~prod Bern(q_i)} log p_y(z) - E_q log p(s|z)
# is the *variational free energy*. Minimizing it is equivalent to maximizing
# an evidence lower bound. The variable q is a vector of feature occupancies,
# not a vocabulary-token probability vector.
#
# We evaluate -F_good + F_bad to score a token's observed hidden activation.
# This is heuristic as a discriminator, since the two lower bounds have
# different approximation errors. The 'noisy' mode computes exact evidence
# by exhaustive sum and is the corresponding mathematical control.

from scipy.special import expit


def collect_hidden_groups(model, tokenizer, calibration, examples, rng, device):
    """Sample hidden states per *example* to avoid leaking examples across splits."""
    import torch
    out = []
    for i, item in enumerate(calibration, 1):
        prompt_ids = tokenizer(make_prompt(item['question'], examples),
                               return_tensors='pt', add_special_tokens=False).input_ids.to(device)
        pair = []
        for solution in (clean_solution(item['answer']), corrupted_solution(item['answer'], rng)):
            completion_ids = tokenizer(' ' + solution + '\n', return_tensors='pt',
                                       add_special_tokens=False).input_ids.to(device)
            ids = torch.cat((prompt_ids, completion_ids), dim=1)
            with torch.inference_mode():
                prediction = model(ids, output_hidden_states=True,
                                   use_cache=False, return_dict=True)
            h = prediction.hidden_states[-1][0, prompt_ids.shape[1]:].float().cpu().numpy()
            selected = np.unique(np.linspace(0, len(h)-1, 8).astype(int))
            pair.append(h[selected])
        out.append(tuple(pair))
        if i % 10 == 0 or i == len(calibration):
            print(f'  calibration {i}/{len(calibration)}', flush=True)
    return out


class FreeEnergyScorer:
    """Exact noisy evidence and approximate variational free-energy corrections."""

    def __init__(self, likelihood_energy, noise=0.12, damping=0.65,
                 gradient_step=0.5):
        if not 0 < noise < 0.5:
            raise ValueError('noise must lie in (0,0.5)')
        self.family = likelihood_energy.family
        self.d = self.family.d
        self.states = self.family.states.astype(float)
        self.loggood = likelihood_energy.good.log_prob(self.family.states)
        self.logbad = likelihood_energy.bad.log_prob(self.family.states)
        self.scale = likelihood_energy.scale
        self.noise = noise
        self.damping = damping
        self.gradient_step = gradient_step
        self.eta_scale = math.log((1.0-noise)/noise)
        self.pairs0 = []
        self.pairs1 = []
        idx = np.arange(len(self.states))
        for i in range(self.d):
            sel0 = idx[(idx & (1 << i)) == 0]
            self.pairs0.append(sel0)
            self.pairs1.append(sel0 | (1 << i))

    def _log_weights(self, rho):
        rho = np.clip(np.asarray(rho, dtype=float), 1e-7, 1-1e-7)
        return self.states @ np.log(rho) + (1-self.states) @ np.log1p(-rho)

    def _log_evidence(self, hidden_obs, logp):
        d = np.sum(self.states != hidden_obs, axis=1)
        return float(logsumexp(logp + (self.d-d)*math.log1p(-self.noise)
                               + d*math.log(self.noise)))

    def _elbo(self, q, eta, logp):
        q = np.clip(q, 1e-7, 1-1e-7)
        weights = np.exp(self._log_weights(q))
        entropy = -float(np.sum(q*np.log(q)+(1-q)*np.log1p(-q)))
        # Omit s-dependent observation normalizer; cancels good vs bad.
        return entropy + float(weights @ logp) + float(eta @ q)

    def _conditional_fields(self, q, logp):
        """Exact product-measure expectation of E[log p(z)|z_i=1]-E[...|z_i=0]."""
        weights = np.exp(self._log_weights(q))
        fields = np.empty(self.d)
        for i in range(self.d):
            idx0, idx1 = self.pairs0[i], self.pairs1[i]
            weights_minus_i = weights[idx0] / (1-q[i])
            fields[i] = weights_minus_i @ (logp[idx1]-logp[idx0])
        return fields

    def _relax(self, obs, logp, method, steps):
        obs = np.asarray(obs, dtype=float)
        eta = self.eta_scale*(2*obs-1)
        q = np.where(obs > 0.5, 1-self.noise, self.noise).astype(float)
        for _ in range(steps):
            fields = self._conditional_fields(q, logp)
            target = eta + fields
            if method == 'mf':
                # Damped, standard coordinate-mean-field self-consistency map:
                # q_i <- sigmoid(eta_i + E_{q_-i}[log p(z_i=1)-log p(z_i=0)]).
                candidate = (1-self.damping)*q + self.damping*expit(target)
            elif method == 'grad':
                # Diagonal Fisher/occupancy mobility gradient ascent of ELBO.
                # Backtracking ensures the variational free energy does not rise.
                grad = np.log((1-q)/q) + target
                step = self.gradient_step
                old = self._elbo(q, eta, logp)
                candidate = q
                while step > 1e-7:
                    attempted = np.clip(q + step*q*(1-q)*grad, 1e-6, 1-1e-6)
                    if self._elbo(attempted, eta, logp) >= old-1e-10:
                        candidate = attempted
                        break
                    step *= 0.5
            else:
                raise ValueError(method)
            q = np.clip(candidate, 1e-6, 1-1e-6)
        return self._elbo(q, eta, logp), q

    def score(self, obs, method='noisy', steps=1):
        obs = np.asarray(obs, dtype=float).reshape(-1, self.d)
        results = []
        for s in obs:
            if method == 'noisy':
                a = self._log_evidence(s, self.loggood)
                b = self._log_evidence(s, self.logbad)
            else:
                a, _ = self._relax(s, self.loggood, method, steps)
                b, _ = self._relax(s, self.logbad, method, steps)
            results.append((a-b)/self.scale)
        return np.asarray(results)


def get_mode_config(mode):
    if mode == 'base':
        return None
    if mode == 'pairwise':
        return ('pairwise', 'raw', 0)
    if mode.startswith(('noisy_', 'mf1_', 'mf4_', 'grad1_', 'grad4_')):
        chunks = mode.split('_')
        method_and_steps, energy_key = chunks[0], chunks[1]
        method = ('noisy' if method_and_steps == 'noisy'
                  else 'mf' if method_and_steps.startswith('mf') else 'grad')
        steps = (0 if method == 'noisy' else int(method_and_steps[-1]))
        return (energy_key, method, steps)
    raise ValueError(f'Unsupported mode: {mode}')


MODES = [
    'base', 'pairwise',
    'noisy_pair', 'mf1_pair', 'mf4_pair', 'grad1_pair', 'grad4_pair',
    'noisy_k', 'mf1_k', 'mf4_k', 'grad1_k', 'grad4_k',
    'noisy_weighted', 'mf1_weighted', 'mf4_weighted', 'grad1_weighted',
]


def decode(model, tok, prompt, mode, mapper, energy_models, free_energy_models,
           strength, top_k, max_new_tokens, device, diagnostics=False):
    import torch
    ids = tok(prompt, return_tensors='pt', add_special_tokens=False).input_ids.to(device)
    start_len = ids.shape[1]
    changed = distinguished = 0
    margin_crossings = 0
    examples = []
    start = time.perf_counter()
    config = get_mode_config(mode)
    with torch.inference_mode():
        for step in range(max_new_tokens):
            out = model(ids, use_cache=False, return_dict=True)
            logits = out.logits[0,-1].float()
            vals, top = torch.topk(logits, top_k)
            chosen = int(top[0])
            if config is not None:
                energy_key, method, steps = config
                extensions = torch.cat((ids.expand(top_k,-1),top[:,None]),dim=1)
                probe = model(extensions,output_hidden_states=True,
                              use_cache=False,return_dict=True)
                s = mapper(probe.hidden_states[-1][:,-1].float().cpu().numpy())
                if method == 'raw':
                    scores = energy_models[energy_key].score(s)
                else:
                    scores = free_energy_models[energy_key].score(s,method,steps)
                # Use the same clipping as the prior experiment; do not scale
                # each test question using its outcomes.
                scores = np.clip(scores,-3.0,3.0)
                adjusted = vals.cpu().numpy() + strength*scores
                new_index = int(np.argmax(adjusted))
                chosen = int(top[new_index])
                distinguished += int(np.ptp(scores)>1e-7)
                if chosen != int(top[0]):
                    margin_crossings += 1
                if diagnostics and len(examples)<5 and (new_index != 0 or step == 0):
                    examples.append({
                        'step':step,
                        'candidate_tokens':[tok.decode([int(t)]) for t in top],
                        'logits':np.round(vals.cpu().numpy(),4).tolist(),
                        'energy_scores':np.round(scores,4).tolist(),
                        'adjusted_logits':np.round(adjusted,4).tolist(),
                        'candidate_states':s.tolist(),
                        'selected_index':new_index,
                    })
            changed += int(chosen != int(top[0]))
            ids = torch.cat((ids,torch.tensor([[chosen]],device=device,dtype=ids.dtype)),dim=1)
            generated = tok.decode(ids[0,start_len:],skip_special_tokens=True)
            if chosen == tok.eos_token_id or (parse_answer(generated) is not None and generated.endswith('\n')):
                break
            if '\nQuestion:' in generated:
                break
    generated = tok.decode(ids[0,start_len:],skip_special_tokens=True)
    return {
        'text':generated, 'answer':parse_answer(generated),
        'changed_tokens':changed, 'distinguished_steps':distinguished,
        'truncated':(ids.shape[1]-start_len >= max_new_tokens),
        'seconds':round(time.perf_counter()-start,3),
        'diagnostics':examples,
        'margin_crossings':margin_crossings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--model', default='Qwen/Qwen2.5-0.5B')
    parser.add_argument('--calibration',type=int,default=80)
    parser.add_argument('--questions',type=int,default=10)
    parser.add_argument('--features',type=int,default=8)
    parser.add_argument('--top-k',type=int,default=5)
    parser.add_argument('--strength',type=float,default=1.0)
    parser.add_argument('--max-new-tokens',type=int,default=256)
    parser.add_argument('--regularization',type=float,default=0.05)
    parser.add_argument('--noise',type=float,default=0.12,
                        help='Latent feature bit-flip probability; NOT output-temperature')
    parser.add_argument('--damping',type=float,default=0.65,
                        help='Damping for mean-field fixed-point updates')
    parser.add_argument('--gradient-step',type=float,default=0.5,
                        help='Initial energy gradient step with backtracking')
    parser.add_argument('--fewshot',type=int,default=2)
    parser.add_argument('--seed',type=int,default=123)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    parser.add_argument('--output',default='qwen_dft_inference_results.json')
    parser.add_argument('--modes',nargs='+',choices=MODES,
                        default=['base','pairwise','noisy_pair','mf1_pair',
                                 'mf4_pair','grad1_pair','mf1_k','mf1_weighted'])
    parser.add_argument('--diagnostics',action='store_true')
    args = parser.parse_args()
    if not 20<=args.calibration or args.questions<1 or not 5<=args.features<=10:
        parser.error('calibration >=20, questions >=1, features in [5,10] required')
    if not 2<=args.top_k<=30 or args.max_new_tokens<16 or args.strength<0:
        parser.error('top-k in [2,30], max-new-tokens >=16, strength >=0 required')
    if not 0<args.noise<0.5 or not 0<args.damping<=1 or args.gradient_step<=0:
        parser.error('noise in (0,0.5), damping in (0,1], gradient-step >0 required')
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError('Install: python -m pip install torch transformers datasets numpy scipy') from exc
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested, but GPU unavailable')
    print('Loading GSM8K: training for calibration, test for evaluation ...',flush=True)
    ds = load_dataset('openai/gsm8k','main')
    train, test = list(ds['train']), list(ds['test'])
    rng.shuffle(train)
    rng.shuffle(test)
    examples = train[:args.fewshot]
    calibration = train[args.fewshot:args.fewshot+args.calibration]
    evaluation = test[:args.questions]
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device).eval()
    model.requires_grad_(False)
    print(f'Loaded {args.model} on {device}; all Qwen parameters frozen.',flush=True)
    print('Collecting correct and synthetically corrupted activation examples ...',flush=True)
    paired_groups = collect_hidden_groups(model,tok,calibration,examples,rng,device)
    # Split by whole problem, not by tokens from the same completion.
    split = len(paired_groups)//2
    pos1 = np.concatenate([p[0] for p in paired_groups[:split]])
    neg1 = np.concatenate([p[1] for p in paired_groups[:split]])
    pos2 = np.concatenate([p[0] for p in paired_groups[split:]])
    neg2 = np.concatenate([p[1] for p in paired_groups[split:]])
    mapper = Binarizer(args.features).fit(pos1,neg1)
    p1,n1 = mapper(pos1), mapper(neg1)
    p2,n2 = mapper(pos2), mapper(neg2)
    directions = learn_directions(p1,n1,min(2,args.features))
    families = {'pair':FeatureFamily(args.features,'pairwise'),
                'k':FeatureFamily(args.features,'kpairwise'),
                'weighted':FeatureFamily(args.features,'weightedmulti',directions)}
    energy_models = {}
    free_energy_models = {}
    print('Hidden dimensions:',mapper.dims.tolist(),flush=True)
    for key,fam in families.items():
        e = LikelihoodEnergy(fam,args.regularization).fit(p2,n2)
        energy_models[key] = e
        free_energy_models[key] = FreeEnergyScorer(e, args.noise,args.damping,args.gradient_step)
        print(f'Energy={key}, states={len(fam.states)}, maxent_features={fam.M.shape[1]}, '
              f'score_scale={e.scale:.3f}',flush=True)
    # 'pairwise' is the exact observed feature-score from the existing experiment.
    # Use the same energy object for pairwise and pair alternatives.
    energy_models['pairwise'] = energy_models['pair']
    stats={m:{'correct':0,'parsed':0,'changed_tokens':0,'distinguished_steps':0,
              'seconds':0.,'truncated':0} for m in args.modes}
    rows=[]
    print('Running methods:',', '.join(args.modes),flush=True)
    for i,item in enumerate(evaluation,1):
        question = item['question']
        gold = gold_answer(item['answer'])
        prompt = make_prompt(question,examples)
        row={'question':question,'gold':gold,'outputs':{}}
        print(f'\n[{i}/{len(evaluation)}] {question}\nGOLD: {gold:g}',flush=True)
        for mode in args.modes:
            r = decode(model,tok,prompt,mode,mapper,energy_models,free_energy_models,
                       args.strength,args.top_k,args.max_new_tokens,device,args.diagnostics)
            r['correct'] = r['answer'] is not None and math.isclose(r['answer'],gold,rel_tol=1e-9,abs_tol=1e-8)
            row['outputs'][mode] = r
            st=stats[mode]
            st['correct']+=int(r['correct'])
            st['parsed']+=int(r['answer'] is not None)
            st['changed_tokens']+=r['changed_tokens']
            st['distinguished_steps']+=r['distinguished_steps']
            st['seconds']+=r['seconds']
            st['truncated']+=int(r['truncated'])
            print(f'  {mode:14} answer={r["answer"]}, correct={r["correct"]}, '
                  f'changed={r["changed_tokens"]}, time={r["seconds"]:.1f}s',flush=True)
            print('    TEXT:',repr(r['text']),flush=True)
        rows.append(row)
        Path(args.output).write_text(json.dumps({
            'settings':vars(args), 'model_frozen':True,
            'hidden_dimensions':mapper.dims.tolist(),
            'collective_directions':directions.tolist(),
            'important_limitations':('Class energies trained with synthetic incorrect solutions; '
                'mean-field evidence bounds need not be equally tight between classes; '
                'methods not compute-matched; no Anthropic implementation is claimed.'),
            'summary':stats,'items':rows},indent=2),encoding='utf-8')
    print('\n===== HELD-OUT GSM8K RESULTS =====',flush=True)
    for mode,st in stats.items():
        print(f'{mode:14} accuracy={st["correct"]}/{len(rows)} ({st["correct"]/len(rows):.1%}) '
              f'parsed={st["parsed"]} changed={st["changed_tokens"]} '
              f'distinguished={st["distinguished_steps"]} '
              f'truncated={st["truncated"]} time={st["seconds"]:.1f}s',flush=True)
    print('Saved:',args.output)


if __name__ == '__main__':
    main()
