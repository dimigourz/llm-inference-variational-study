#!/usr/bin/env python3
"""Frozen Qwen 2.5-0.5B: weighted collective maximum-entropy inference experiment.

This is a RESEARCH PROTOTYPE inspired by K-pairwise models of neural populations.
It is NOT Dario Amodei's LLM algorithm, and does NOT reproduce any undisclosed
OpenAI/Anthropic inference procedure.

Compare, with the SAME frozen Qwen model and same evaluation questions:
  base:          ordinary greedy next-token decoding
  pairwise:      class-conditional pairwise maximum-entropy correction
  kpairwise:     class-conditional pairwise + unweighted V(K)
  weighted1:     pairwise + nonlinear V(w_1 · s), weighted direction from calibration
  weightedmulti:pairwise + nonlinear sum_m V_m(w_m · s)
  weightedmulti_noglobal: same fitted model as weightedmulti, with global term
                           switched off *only at decoding* (causal ablation)

Binary s is obtained by thresholding selected Qwen hidden dimensions. A separate
calibration subset learns collective directions; remaining calibration examples
fit the energy distributions. Exact partition functions use all 2**features states.

The nonlinear weighted potentials are smooth cubic/quartic functions of collective
projections. Their portions representable by fields/pair interactions are removed.
No Qwen weights are modified. We score top-k candidate *next-token* hidden states.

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


def decode(model,tok,prompt,mode,mapper,energies,strength,top_k,max_new_tokens,
           device,show_diagnostics=False):
    import torch
    ids = tok(prompt,return_tensors='pt',add_special_tokens=False).input_ids.to(device)
    begin = ids.shape[1]
    changed = distinguished = global_distinct = scored = 0
    token_diagnostics = []
    start = time.perf_counter()
    with torch.inference_mode():
        for step in range(max_new_tokens):
            out = model(ids,use_cache=False,return_dict=True)
            logits = out.logits[0,-1].float()
            vals, top = torch.topk(logits,top_k)
            baseline_token = int(top[0])
            chosen_token = baseline_token
            if mode != 'base':
                # One batch of top-k candidate next-token hidden states.
                extensions = torch.cat((ids.expand(top_k,-1),top[:,None]),dim=1)
                probe = model(extensions,output_hidden_states=True,use_cache=False,return_dict=True)
                s = mapper(probe.hidden_states[-1][:,-1].float().cpu().numpy())
                energy_obj = energies['weightedmulti'] if mode=='weightedmulti_noglobal' else energies[mode]
                global_score = energy_obj.global_score(s)
                unmodified_score = energy_obj.score(s)
                if mode == 'weightedmulti_noglobal':
                    unmodified_score = unmodified_score - global_score
                score = np.clip(unmodified_score,-3,3)
                adjusted = vals.cpu().numpy()+strength*score
                chosen_token = int(top[int(np.argmax(adjusted))])
                scored += 1
                distinguished += bool(np.ptp(score)>1e-6)
                global_distinct += bool(np.ptp(global_score)>1e-6)
                if show_diagnostics and len(token_diagnostics)<3 and np.ptp(global_score)>1e-5:
                    token_diagnostics.append({
                        'step':step,
                        'candidate_tokens':[tok.decode([int(t)]) for t in top],
                        'raw_logits':np.round(vals.cpu().numpy(),3).tolist(),
                        'energy':np.round(score,3).tolist(),
                        'global_only':np.round(global_score,3).tolist(),
                        'binary_state_count':len(np.unique(s,axis=0))})
            changed += int(chosen_token != baseline_token)
            ids = torch.cat((ids,torch.tensor([[chosen_token]],device=device,dtype=ids.dtype)),dim=1)
            generated = tok.decode(ids[0,begin:],skip_special_tokens=True)
            if chosen_token==tok.eos_token_id:
                break
            if parse_answer(generated) is not None and generated.endswith('\n'):
                break
            if '\nQuestion:' in generated:
                break
    generated = tok.decode(ids[0,begin:],skip_special_tokens=True)
    return {'text':generated,'answer':parse_answer(generated),
            'changed_tokens':changed,'distinguished_steps':distinguished,
            'global_distinguished_steps':global_distinct,'scored_steps':scored,
            'truncated':len(ids[0])-begin>=max_new_tokens,
            'seconds':round(time.perf_counter()-start,3),
            'diagnostics':token_diagnostics}


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--model',default='Qwen/Qwen2.5-0.5B')
    parser.add_argument('--calibration',type=int,default=80)
    parser.add_argument('--questions',type=int,default=10)
    parser.add_argument('--features',type=int,default=8)
    parser.add_argument('--collective-dirs',type=int,default=2)
    parser.add_argument('--top-k',type=int,default=3)
    parser.add_argument('--strength',type=float,default=1.0)
    parser.add_argument('--regularization',type=float,default=0.05)
    parser.add_argument('--max-new-tokens',type=int,default=256)
    parser.add_argument('--fewshot',type=int,default=2)
    parser.add_argument('--seed',type=int,default=123)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    parser.add_argument('--output',default='qwen_weighted_collective_results.json')
    parser.add_argument('--modes',nargs='+',default=['base','pairwise','kpairwise','weighted1','weightedmulti_noglobal','weightedmulti'],
                        choices=['base','pairwise','kpairwise','weighted1','weightedmulti_noglobal','weightedmulti'])
    parser.add_argument('--diagnostics',action='store_true',help='Record candidate logits and global-only corrections')
    args=parser.parse_args()
    if args.calibration<20 or args.questions<1 or not 5<=args.features<=10:
        parser.error('Need calibration >=20, questions>=1, features in [5,10]')
    if args.collective_dirs<2 or args.collective_dirs>args.features:
        parser.error('Need 2 <= collective-dirs <= features')
    if args.top_k<2 or args.top_k>30 or args.max_new_tokens<16 or args.strength<0:
        parser.error('Need 2 <= top-k <= 30, max-new-tokens>=16, strength>=0')
    try:
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError('Install: python -m pip install torch transformers datasets numpy scipy') from exc

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng=random.Random(args.seed)
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but no GPU found')

    print('Loading GSM8K (train for calibration, test for evaluation) ...',flush=True)
    ds=load_dataset('openai/gsm8k','main')
    train=list(ds['train']); test=list(ds['test'])
    rng.shuffle(train);rng.shuffle(test)
    examples=train[:args.fewshot]
    calibration=train[args.fewshot:args.fewshot+args.calibration]
    evaluation=test[:args.questions]
    print(f'Loading frozen {args.model} on {device} ...',flush=True)
    tok=AutoTokenizer.from_pretrained(args.model)
    model=AutoModelForCausalLM.from_pretrained(args.model).to(device).eval()
    model.requires_grad_(False)

    print('Collecting labelled good/corrupted hidden states ...',flush=True)
    pos,neg=collect_hidden(model,tok,calibration,examples,rng,device)
    # Split calibration by EXAMPLE, not by token, to avoid correlated-state leakage.
    # Eight hidden states are sampled per solution.
    split=args.calibration//2
    pos1,neg1=pos[:split*8],neg[:split*8]
    pos2,neg2=pos[split*8:],neg[split*8:]
    if len(pos1)<args.features or len(pos2)<args.features:
        raise RuntimeError('Insufficient calibration states; increase --calibration')
    mapper=Binarizer(args.features).fit(pos1,neg1)
    p1,n1=mapper(pos1),mapper(neg1)
    p2,n2=mapper(pos2),mapper(neg2)
    directions=learn_directions(p1,n1,args.collective_dirs)
    print('Chosen hidden dimensions:',mapper.dims.tolist())
    print('Learned weighted collective directions:',np.round(directions,3).tolist(),flush=True)
    print(f'State sets: projections good/bad={len(p1)}/{len(n1)}, '
          f'MaxEnt-fitting good/bad={len(p2)}/{len(n2)}',flush=True)

    energies={}
    for mode in ['pairwise','kpairwise','weighted1','weightedmulti']:
        dirs=directions[:1] if mode=='weighted1' else directions
        fam=FeatureFamily(args.features,mode,dirs)
        model_energy=LikelihoodEnergy(fam,args.regularization).fit(p2,n2)
        energies[mode]=model_energy
        # Independent calibration data for these measurements (not test answers).
        contrast=model_energy.score(p1).mean()-model_energy.score(n1).mean()
        print(f'  {mode:13} global_feature_count={fam.extra_dim}, '
              f'direction-fit-split score gap={contrast:+.4f} (not independent validation)',flush=True)

    totals={m:{'correct':0,'parsed':0,'changed_tokens':0,'scored_steps':0,
               'distinguished_steps':0,'global_distinguished_steps':0,
               'seconds':0.0,'truncations':0} for m in args.modes}
    results=[]
    for i,item in enumerate(evaluation,1):
        q=item['question']; truth=gold_answer(item['answer'])
        prompt=make_prompt(q,examples)
        row={'question':q,'gold':truth,'outputs':{}}
        print(f'\n[{i}/{len(evaluation)}] {q}\n  GOLD: {to_number(truth)}',flush=True)
        for mode in args.modes:
            output=decode(model,tok,prompt,mode,mapper,energies,args.strength,
                          args.top_k,args.max_new_tokens,device,args.diagnostics)
            answer=output['answer']
            output['correct']=(answer is not None and math.isclose(answer,truth,rel_tol=1e-9,abs_tol=1e-8))
            row['outputs'][mode]=output
            stats=totals[mode]
            stats['correct']+=int(output['correct'])
            stats['parsed']+=int(answer is not None)
            stats['changed_tokens']+=output['changed_tokens']
            stats['scored_steps']+=output['scored_steps']
            stats['distinguished_steps']+=output['distinguished_steps']
            stats['global_distinguished_steps']+=output['global_distinguished_steps']
            stats['seconds']+=output['seconds']
            stats['truncations']+=int(output['truncated'])
            print(f'  {mode:13} answer={answer}, correct={output["correct"]}, '
                  f'changes={output["changed_tokens"]}, global_diff={output["global_distinguished_steps"]}, '
                  f'time={output["seconds"]:.1f}s',flush=True)
            print('    TEXT:',repr(output['text']),flush=True)
        results.append(row)
        Path(args.output).write_text(json.dumps({
            'model_frozen':True,'settings':vars(args),
            'hidden_dimensions':mapper.dims.tolist(),
            'collective_directions':directions.tolist(),
            'disclaimer':'Research prototype; labelled synthetic-negative calibration; not Anthropic algorithm; not compute matched.',
            'aggregate':totals,'items':results},indent=2),encoding='utf-8')
    print('\n===== HELD-OUT GSM8K RESULTS =====')
    for mode,s in totals.items():
        print(f'{mode:13} accuracy={s["correct"]}/{len(results)} ({s["correct"]/len(results):.1%}), '
              f'parsed={s["parsed"]}, token_changes={s["changed_tokens"]}, '
              f'distinct={s["distinguished_steps"]}/{s["scored_steps"]}, '
              f'global_distinct={s["global_distinguished_steps"]}/{s["scored_steps"]}, '
              f'time={s["seconds"]:.1f}s',flush=True)
    if 'weightedmulti' in totals and 'kpairwise' in totals:
        print('Weighted multi - K-pairwise correctly solved:',
              totals['weightedmulti']['correct']-totals['kpairwise']['correct'])
    if 'weightedmulti' in totals and 'weightedmulti_noglobal' in totals:
        print('Weighted multi WITH global - SAME fit WITHOUT global:',
              totals['weightedmulti']['correct']-totals['weightedmulti_noglobal']['correct'])
    print('Saved:',args.output)


if __name__=='__main__':
    main()
