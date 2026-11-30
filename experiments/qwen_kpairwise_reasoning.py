#!/usr/bin/env python3
"""Frozen Qwen2.5-0.5B: K-pairwise-inspired inference on GSM8K word problems.

NOT a reproduced Anthropic/Amodei inference algorithm.

Three decoders: original greedy, pairwise energy, and K-pairwise energy.
The neural model is frozen. Small MaxEnt models are learned using GSM8K train
solutions and deliberately corrupted train solutions; held-out GSM8K *test*
problems are never seen in calibration.

This is an exploratory test, not a definitive method: classifying hidden states
of teacher-written right/wrong solutions does not guarantee that a corrected
next-token distribution will improve mathematical reasoning.

Needs: torch transformers datasets scipy numpy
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


def get_gold(answer):
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", answer)
    if not m:
        raise ValueError('GSM8K entry has no #### numeric answer')
    return float(m.group(1).replace(',', ''))


def num_string(x):
    return str(int(x)) if float(x).is_integer() else str(x)


def clean_solution(answer):
    """Remove dataset calculation annotations, preserve human reasoning."""
    answer = re.sub(r'<<[^<>]*>>', '', answer).strip()
    answer = re.sub(r'####\s*(-?[\d,]+(?:\.\d+)?)',
                    r'Final answer: \1', answer)
    return answer


def bad_solution(answer, rng):
    """Create a deliberately inconsistent reasoning trace, not just wrong style.

    Half of the time corrupt one annotated intermediate result in the prose.
    Otherwise corrupt the final numerical answer. No 'bad' instruction tags.
    """
    raw = answer
    annotations = list(re.finditer(r'<<[^<>]*?=(-?\d+(?:\.\d+)?)>>', raw))
    offset = rng.choice([-12, -7, -3, 2, 5, 11])
    if annotations and rng.random() < 0.75:
        target = rng.choice(annotations)
        old = target.group(1)
        new = num_string(float(old) + offset)
        # In GSM8K, the equation's value is typically repeated immediately
        # following the <<...>> marker. Alter that visible result.
        raw = raw[:target.end()] + re.sub(
            r'^' + re.escape(old) + r'(?=\D|$)',
            new, raw[target.end():], count=1
        )
    else:
        m = re.search(r'(####\s*)(-?[\d,]+(?:\.\d+)?)', raw)
        if m:
            new = num_string(float(m.group(2).replace(',', '')) + offset)
            raw = raw[:m.start(2)] + new + raw[m.end(2):]
    return clean_solution(raw)


def build_prompt(question, examples):
    instruction = ('Solve each word problem carefully. Explain the necessary steps, '
                   'then finish with exactly one line: Final answer: <number>\n\n')
    fewshot = ''.join(
        f'Question: {ex["question"]}\nSolution: {clean_solution(ex["answer"])}\n\n'
        for ex in examples
    )
    return instruction + fewshot + f'Question: {question}\nSolution:'


def get_generated_answer(text):
    """Never use an arbitrary intermediate number as the final prediction."""
    matches = list(re.finditer(
        r'Final\s+answer\s*:\s*\$?\s*(-?[\d,]+(?:\.\d+)?)',
        text, flags=re.IGNORECASE))
    if not matches:
        return None
    return float(matches[-1].group(1).replace(',', ''))


class BinaryFeatures:
    def __init__(self, n):
        self.n = n
        self.dims = None
        self.thresholds = None

    def fit(self, positives, negatives):
        a = np.asarray(positives, dtype=np.float64)
        b = np.asarray(negatives, dtype=np.float64)
        pool = np.concatenate((a, b), axis=0)
        std = np.std(pool, axis=0) + 1e-3
        effect = np.abs(a.mean(0) - b.mean(0)) / std
        self.dims = np.argsort(effect)[-self.n:]
        self.thresholds = np.median(pool[:, self.dims], axis=0)
        return self

    def __call__(self, hidden):
        h = np.asarray(hidden, dtype=np.float64)
        return (h[..., self.dims] > self.thresholds).astype(np.int64)


def all_binary_states(d):
    i = np.arange(2**d, dtype=np.uint32)
    return ((i[:, None] >> np.arange(d)) & 1).astype(np.int64)


class ExactMaxEnt:
    """Finite state, regularized exponential family.

    Full model adds V(K) using a basis orthogonal to constant, K, K*(K-1)/2.
    This removes gauge degeneracy with independent/pairwise terms.
    """
    def __init__(self, d, include_global, reg=0.05):
        self.d = d
        self.reg = reg
        self.include_global = include_global
        self.ii, self.jj = np.triu_indices(d, k=1)
        counts = np.arange(d+1, dtype=np.float64)
        gauge = np.column_stack((np.ones(d+1), counts, counts*(counts-1)/2))
        self.global_basis = null_space(gauge.T) if include_global else None
        self.states = all_binary_states(d)
        self.M = self.features(self.states)
        self.w = None
        self.logZ = None

    def features(self, states):
        z = np.asarray(states, dtype=np.int64).reshape(-1, self.d)
        x = np.column_stack((z, z[:, self.ii]*z[:, self.jj])).astype(float)
        if self.include_global:
            x = np.column_stack((x, self.global_basis[z.sum(axis=1)]))
        return x

    def fit(self, observations):
        obs = self.features(observations).mean(0)
        def loss_grad(w):
            scores = self.M @ w
            logZ = logsumexp(scores)
            probs = np.exp(scores - logZ)
            loss = logZ - obs @ w + (self.reg / 2)* (w @ w)
            grad = self.M.T @ probs - obs + self.reg*w
            return float(loss), grad
        opt = minimize(loss_grad, np.zeros(self.M.shape[1]), jac=True,
                       method='L-BFGS-B', options={'maxiter': 200})
        if not opt.success:
            print('  MaxEnt optimizer warning:', opt.message)
        self.w = opt.x
        self.logZ = logsumexp(self.M @ self.w)
        return self

    def log_prob(self, states):
        return self.features(states) @ self.w - self.logZ


class BinaryEnergy:
    def __init__(self, d, include_global, reg):
        self.good = ExactMaxEnt(d, include_global, reg)
        self.bad = ExactMaxEnt(d, include_global, reg)
        self.scale = 1

    def fit(self, good, bad):
        self.good.fit(good)
        self.bad.fit(bad)
        distribution = np.r_[good, bad]
        self.scale = max(1., float(np.std(self._raw(distribution))))
        return self

    def _raw(self, s):
        return self.good.log_prob(s) - self.bad.log_prob(s)

    def score(self, s):
        return self._raw(s) / self.scale


def collect_calibration_hidden(model, tokenizer, calibration, examples, rng, device):
    import torch
    positives, negatives = [], []
    for k, item in enumerate(calibration, 1):
        prefix_ids = tokenizer(build_prompt(item['question'], examples),
                               return_tensors='pt', add_special_tokens=False).input_ids.to(device)
        good = clean_solution(item['answer'])
        bad = bad_solution(item['answer'], rng)
        for is_good, solution in ((True, good), (False, bad)):
            answer_ids = tokenizer(' ' + solution + '\n', return_tensors='pt',
                                   add_special_tokens=False).input_ids.to(device)
            with torch.inference_mode():
                input_ids = torch.cat([prefix_ids, answer_ids], dim=1)
                result = model(input_ids, output_hidden_states=True,
                               use_cache=False, return_dict=True)
                hidden = result.hidden_states[-1][0, prefix_ids.shape[1]:].float().cpu().numpy()
            # Fixed number of states per solution, including final ones.
            if len(hidden) > 0:
                indices = np.unique(np.linspace(0, len(hidden)-1, 8).astype(int))
                (positives if is_good else negatives).extend(hidden[indices])
        if k % 10 == 0 or k == len(calibration):
            print(f'  calibration {k}/{len(calibration)}', flush=True)
    return np.asarray(positives), np.asarray(negatives)


def decode(model, tok, prompt, mode, feature_map, pairwise, kpairwise,
           strength, topk, max_tokens, device, diagnostic_steps=2):
    """Frozen greedy generation, optionally adjusting top-k next-token logits.

    Uncached full-prefix candidate lookahead; slower by design. We report this.
    Stop when a Final answer line ends, not at an arbitrary first newline.
    """
    import torch
    ids = tok(prompt, return_tensors='pt', add_special_tokens=False).input_ids.to(device)
    begin = ids.shape[1]
    changes = 0
    scored_steps = 0
    distinguished_steps = 0
    first_diagnostics = []
    start = time.perf_counter()
    with torch.inference_mode():
        for step in range(max_tokens):
            raw = model(ids, use_cache=False, return_dict=True)
            next_logits = raw.logits[0, -1].float()
            vals, choices = torch.topk(next_logits, topk)
            baseline = int(choices[0])
            chosen = baseline
            if mode != 'base':
                full_ids = torch.cat([ids.expand(topk, -1), choices[:, None]], dim=1)
                probe = model(full_ids, output_hidden_states=True,
                              use_cache=False, return_dict=True)
                states = feature_map(probe.hidden_states[-1][:, -1].float().cpu().numpy())
                energy = pairwise if mode == 'pairwise' else kpairwise
                corrections = np.clip(energy.score(states), -3, 3)
                adjusted = vals.cpu().numpy() + strength*corrections
                chosen = int(choices[np.argmax(adjusted)])
                scored_steps += 1
                if np.ptp(corrections) > 1e-6:
                    distinguished_steps += 1
                if len(first_diagnostics) < diagnostic_steps:
                    first_diagnostics.append({
                        'step': step,
                        'candidates': [tok.decode([int(t)]) for t in choices],
                        'logits': np.round(vals.cpu().numpy(), 4).tolist(),
                        'energy_corrections': np.round(corrections, 4).tolist(),
                        'distinct_binary_states': len(np.unique(states, axis=0)),
                    })
            changes += chosen != baseline
            ids = torch.cat([ids, torch.tensor([[chosen]], dtype=ids.dtype, device=device)], 1)
            completion = tok.decode(ids[0, begin:], skip_special_tokens=True)
            if chosen == tok.eos_token_id:
                break
            if get_generated_answer(completion) is not None and completion.endswith('\n'):
                break
            if '\nQuestion:' in completion:
                break
    elapsed = time.perf_counter()-start
    completion = tok.decode(ids[0, begin:], skip_special_tokens=True)
    return {
        'text': completion,
        'parsed_answer': get_generated_answer(completion),
        'changed_tokens': int(changes),
        'scored_steps': scored_steps,
        'distinguished_steps': distinguished_steps,
        'seconds': round(elapsed, 3),
        'first_diagnostics': first_diagnostics,
        'truncated': bool(len(ids[0])-begin >= max_tokens),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', default='Qwen/Qwen2.5-0.5B')
    ap.add_argument('--calibration', type=int, default=40)
    ap.add_argument('--questions', type=int, default=10)
    ap.add_argument('--features', type=int, default=6)
    ap.add_argument('--top-k', type=int, default=3)
    ap.add_argument('--strength', type=float, default=1.0)
    ap.add_argument('--regularization', type=float, default=0.05)
    ap.add_argument('--max-new-tokens', type=int, default=256)
    ap.add_argument('--fewshot', type=int, default=2)
    ap.add_argument('--seed', type=int, default=123)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    ap.add_argument('--output', default='qwen_kpairwise_gsm8k_results.json')
    args = ap.parse_args()
    if args.calibration < 8 or args.questions < 1 or not 3 <= args.features <= 10:
        ap.error('Need calibration >= 8, questions >= 1, 3 <= features <= 10')
    if args.top_k < 2 or args.max_new_tokens < 10 or args.fewshot < 0:
        ap.error('Need top-k >= 2, max-new-tokens >= 10, fewshot >= 0')

    try:
        import torch
        from datasets import load_dataset
        from transformers import AutoTokenizer, AutoModelForCausalLM
    except ImportError as e:
        raise RuntimeError('Install: python -m pip install torch transformers datasets numpy scipy') from e

    torch.set_num_threads(args.threads)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU available')

    print('Loading real GSM8K train/test split ...', flush=True)
    dataset = load_dataset('openai/gsm8k', 'main')
    train = list(dataset['train'])
    test = list(dataset['test'])
    rng.shuffle(train)
    rng.shuffle(test)
    examples = train[:args.fewshot]
    calibration = train[args.fewshot:args.fewshot+args.calibration]
    evaluation = test[:args.questions]
    print(f'Loading frozen {args.model} on {device} ...', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device).eval()
    model.requires_grad_(False)

    print('Collecting positive and corrupted TRAIN-solution activations ...', flush=True)
    pos, neg = collect_calibration_hidden(model, tokenizer, calibration, examples, rng, device)
    print(f'Calibration states: good={len(pos)}, corrupted={len(neg)}')
    mapper = BinaryFeatures(args.features).fit(pos, neg)
    sp, sn = mapper(pos), mapper(neg)
    print('Fitting pairwise and full K-pairwise models ...', flush=True)
    pair = BinaryEnergy(args.features, False, args.regularization).fit(sp, sn)
    kp = BinaryEnergy(args.features, True, args.regularization).fit(sp, sn)
    print('Selected hidden dimensions:', mapper.dims.tolist())

    results = []
    aggregate = {m: {'correct': 0, 'changed_tokens': 0, 'seconds': 0.,
                     'scored_steps': 0, 'distinguished_steps': 0, 'truncations': 0}
                 for m in ('base', 'pairwise', 'kpairwise')}
    for j, item in enumerate(evaluation, 1):
        question = item['question']
        truth = get_gold(item['answer'])
        prompt = build_prompt(question, examples)
        print(f'\n[{j}/{len(evaluation)}] {question}\n  GOLD: {num_string(truth)}', flush=True)
        row = {'question': question, 'gold': truth, 'outputs': {}}
        for mode in aggregate:
            result = decode(model, tokenizer, prompt, mode, mapper, pair, kp,
                            args.strength, args.top_k, args.max_new_tokens, device)
            predicted = result['parsed_answer']
            result['correct'] = (predicted is not None and
                                 math.isclose(predicted, truth, rel_tol=1e-9, abs_tol=1e-8))
            row['outputs'][mode] = result
            stats = aggregate[mode]
            stats['correct'] += int(result['correct'])
            stats['changed_tokens'] += result['changed_tokens']
            stats['seconds'] += result['seconds']
            stats['scored_steps'] += result['scored_steps']
            stats['distinguished_steps'] += result['distinguished_steps']
            stats['truncations'] += int(result['truncated'])
            print(f'  {mode:9}: answer={predicted}, correct={result["correct"]}, '
                  f'token_changes={result["changed_tokens"]}, '
                  f'distinct_steps={result["distinguished_steps"]}, '
                  f'time={result["seconds"]:.1f}s', flush=True)
            print('  TEXT:', repr(result['text']), flush=True)
        results.append(row)
        # Write incrementally so interrupted runs still have useful evidence.
        Path(args.output).write_text(json.dumps({
            'model_frozen': True, 'arguments': vars(args), 'selected_dimensions': mapper.dims.tolist(),
            'notes': ('Exploratory, calibrated on reference and synthetically corrupted solutions; '
                      'not demonstrated to match Anthropic inference. Decode is not compute matched.'),
            'aggregate': aggregate, 'items': results}, indent=2), encoding='utf-8')
    print('\n========== GSM8K HELD-OUT RESULTS ==========')
    for mode, a in aggregate.items():
        print(f'{mode:9} accuracy={a["correct"]}/{len(results)} '
              f'({a["correct"]/len(results):.1%}), changes={a["changed_tokens"]}, '
              f'distinguished steps={a["distinguished_steps"]}/{a["scored_steps"]}, '
              f'truncations={a["truncations"]}, time={a["seconds"]:.1f}s')
    print('Saved:', args.output)


if __name__ == '__main__':
    main()
