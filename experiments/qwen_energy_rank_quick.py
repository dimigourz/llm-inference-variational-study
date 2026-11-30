#!/usr/bin/env python3
"""Does a frozen Qwen's hidden-state MaxEnt energy predict its *own* reasoning errors?

Experiment, NOT a reproduction of Anthropic/OpenAI techniques.

1) Sample naturally generated answers to GSM8K TRAIN and TEST problems.
2) On each question with both correct and incorrect responses, form matched
   correct/incorrect pairs. No synthetic corruptions and no answer steering.
3) Extract Qwen hidden states at the halfway point and just BEFORE the final
   answer line (to avoid directly encoding the declared final answer).
4) Fit independent, pairwise, and K-pairwise binary MaxEnt density-ratio
   models on TRAIN questions only. Select features using TRAIN only.
5) Measure on unseen TEST questions: does the energy prefer the correct
   trajectory in a matched pair more often than 50%? Compare against
   original Qwen's mean token log-probability and length controls.

The labels are based on final numerical answer agreement, not formal proof
of reasoning correctness. Results apply to ambiguous questions where Qwen
sampled BOTH a correct and incorrect answer, not all GSM8K questions.

Requirements: python -m pip install -U numpy scipy torch transformers datasets
"""
import argparse
import hashlib
import json
import math
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.linalg import null_space
from scipy.special import logsumexp

ANSWER_LINE = re.compile(r'(?im)^\s*Final\s+answer\s*:\s*([^\n]*)')
NUMBER = re.compile(r'(?<![\w.])-?\$?\s*[\d,]+(?:\.\d+)?')


def parse_answer(text):
    matches = list(ANSWER_LINE.finditer(text))
    if not matches:
        return None
    m = NUMBER.search(matches[0].group(1))
    if not m:
        return None
    try:
        return float(m.group(0).replace('$', '').replace(',', '').strip())
    except ValueError:
        return None


def gold_answer(answer):
    m = re.search(r'####\s*(-?[\d,]+(?:\.\d+)?)', answer)
    if not m:
        raise ValueError('Missing GSM8K gold numeric answer')
    return float(m.group(1).replace(',', ''))


def fewshot_solution(answer):
    answer = re.sub(r'<<[^<>]*>>', '', answer)
    return re.sub(r'####\s*(-?[\d,]+(?:\.\d+)?)',
                  r'Final answer: \1', answer).strip()


def prompt_for(question, examples):
    header = ('Solve the word problem carefully and explain your calculations. '
              'End with exactly one line: Final answer: <number>\n\n')
    demos = ''.join(f'Question: {e["question"]}\nSolution: '
                    f'{fewshot_solution(e["answer"])}\n\n' for e in examples)
    return header + demos + f'Question: {question}\nSolution:'


def before_final(text):
    m = ANSWER_LINE.search(text)
    return text[:m.start()].rstrip() if m else ''


def make_pairs(rows, max_pairs):
    pairs = []
    for row in rows:
        good, bad = [], []
        for result in row['responses']:
            if result['valid']:
                (good if result['correct'] else bad).append(result)
        n = min(len(good), len(bad), max_pairs)
        for i in range(n):
            pairs.append({'qid': row['id'], 'question': row['question'],
                          'prompt': row['prompt'], 'good': good[i], 'bad': bad[i]})
    return pairs


def state_table(d):
    ids = np.arange(2**d, dtype=np.uint32)
    return ((ids[:, None] >> np.arange(d)) & 1).astype(np.float64)


class MaxEnt:
    def __init__(self, d, kind='pairwise', reg=0.15):
        self.d, self.kind, self.reg = d, kind, reg
        self.states = state_table(d)
        i, j = np.triu_indices(d, k=1)
        self.i, self.j = i, j
        self.global_basis = None
        if kind == 'kpairwise':
            k = np.arange(d+1, dtype=np.float64)
            gauge = np.column_stack([np.ones(d+1), k, k*(k-1)/2])
            self.global_basis = null_space(gauge.T)
        self.F = self.featurize(self.states)
        self.w = None
        self.z = None

    def featurize(self, x):
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.d)
        parts = [x]
        if self.kind in ('pairwise', 'kpairwise'):
            parts.append(x[:, self.i]*x[:, self.j])
        if self.kind == 'kpairwise':
            k = x.sum(axis=1).astype(int)
            parts.append(self.global_basis[k])
        return np.column_stack(parts)

    def fit(self, x):
        mean_f = self.featurize(x).mean(axis=0)

        def objective(w):
            z = self.F@w
            lz = logsumexp(z)
            prob = np.exp(z-lz)
            loss = lz-mean_f@w+0.5*self.reg*np.dot(w,w)
            grad = self.F.T@prob-mean_f+self.reg*w
            return loss, grad

        opt = minimize(objective, np.zeros(self.F.shape[1]), jac=True,
                       method='L-BFGS-B', options={'maxiter': 300, 'ftol': 1e-10})
        if not opt.success:
            print('Warning: MaxEnt fit:', opt.message, flush=True)
        self.w = opt.x
        self.z = float(logsumexp(self.F@self.w))
        return self

    def log_prob(self, x):
        return self.featurize(x)@self.w-self.z


class ContrastiveEnergy:
    def __init__(self, d, kind, reg):
        self.good = MaxEnt(d, kind, reg)
        self.bad = MaxEnt(d, kind, reg)

    def fit(self, good, bad):
        self.good.fit(good)
        self.bad.fit(bad)
        return self

    def score(self, binary):
        return self.good.log_prob(binary)-self.bad.log_prob(binary)


class FeatureMap:
    def __init__(self, d):
        self.d = d

    def fit(self, good, bad):
        allx = np.concatenate([good, bad])
        sigma = allx.std(axis=0)+1e-3
        delta = np.abs(good.mean(axis=0)-bad.mean(axis=0))/sigma
        self.dims = np.argsort(delta)[-self.d:]
        self.thresholds = np.median(allx[:, self.dims], axis=0)
        return self

    def __call__(self, x):
        x = np.asarray(x)
        return (x[..., self.dims] > self.thresholds).astype(np.int64)


def generate_rows(model, tokenizer, items, examples, samples, temperature,
                  top_p, max_tokens, device, cache_file, cache_key):
    import torch
    cached = {'key': cache_key, 'rows': {}}
    if cache_file.exists():
        cached = json.loads(cache_file.read_text())
        if cached.get('key') != cache_key:
            raise RuntimeError(f'{cache_file} was created using different arguments. '
                               'Use --samples-cache with a different filename.')
    for i, (split, item) in enumerate(items, 1):
        qid = f'{split}:{item["id"]}'
        if qid in cached['rows']:
            continue
        prompt = prompt_for(item['question'], examples)
        ids = tokenizer(prompt, add_special_tokens=False, return_tensors='pt').input_ids.to(device)
        with torch.inference_mode():
            out = model.generate(input_ids=ids, do_sample=True,
                                 num_return_sequences=samples, temperature=temperature,
                                 top_p=top_p, max_new_tokens=max_tokens,
                                 pad_token_id=tokenizer.eos_token_id,
                                 eos_token_id=tokenizer.eos_token_id)
        completions = tokenizer.batch_decode(out[:, ids.shape[1]:], skip_special_tokens=True)
        results, seen = [], set()
        truth = gold_answer(item['answer'])
        for text in completions:
            text = text.split('\nQuestion:')[0]
            if text in seen:
                continue
            seen.add(text)
            pred = parse_answer(text)
            prefinal = before_final(text)
            valid = pred is not None and len(tokenizer.encode(prefinal, add_special_tokens=False)) >= 8
            correct = (valid and math.isclose(pred, truth, rel_tol=1e-9, abs_tol=1e-8))
            results.append({'text': text, 'prefinal': prefinal, 'answer': pred,
                            'valid': bool(valid), 'correct': bool(correct)})
        cached['rows'][qid] = {'id': qid, 'split': split, 'question': item['question'],
                               'gold': truth, 'prompt': prompt, 'responses': results}
        cache_file.write_text(json.dumps(cached), encoding='utf-8')
        valid_responses = [r for r in results if r['valid']]
        n_good = sum(r['correct'] for r in valid_responses)
        print(f'  [{i}/{len(items)}] {qid} valid={len(valid_responses)} '
              f'correct={n_good} wrong={len(valid_responses)-n_good}', flush=True)
    return [cached['rows'][f'{split}:{item["id"]}'] for split, item in items]


def extract_snapshot(model, tokenizer, prompt, response, device):
    """Teacher-force only the explanation BEFORE Final answer; never the declared final answer."""
    import torch
    prompt_ids = tokenizer(prompt, add_special_tokens=False, return_tensors='pt').input_ids.to(device)
    explanation = response['prefinal']
    reason_ids = tokenizer(explanation, add_special_tokens=False,
                           return_tensors='pt').input_ids.to(device)
    P, R = prompt_ids.shape[1], reason_ids.shape[1]
    if R < 8:
        raise ValueError('Too few reasoning tokens')
    with torch.inference_mode():
        tokens = torch.cat([prompt_ids, reason_ids], dim=1)
        out = model(tokens, output_hidden_states=True, use_cache=False,
                    return_dict=True)
        final = out.hidden_states[-1][0]
        midpoint = P + (R-1)//2
        half = final[midpoint].float().cpu().numpy().tolist()
        prefinal = final[-1].float().cpu().numpy().tolist()
        logits = out.logits[0, P-1:P+R-1].float()
        targets = reason_ids[0]
        log_probs = torch.log_softmax(logits, dim=-1)
        token_lp = log_probs.gather(1, targets[:, None]).squeeze(1)
        mean_logp_half = token_lp[:(R+1)//2].mean().item()
        mean_logp_prefinal = token_lp.mean().item()
    return {'half': half, 'prefinal': prefinal,
            'mean_logprob_half': mean_logp_half,
            'mean_logprob_prefinal': mean_logp_prefinal,
            'reason_tokens': R}


def bootstrap_ci(vals, seed=123, n=2000):
    arr = np.asarray(vals, dtype=float)
    if len(arr) == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    b = np.mean(rng.choice(arr, size=(n, len(arr)), replace=True), axis=1)
    return [round(float(v), 4) for v in np.percentile(b, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', default='Qwen/Qwen2.5-0.5B')
    ap.add_argument('--train-problems', type=int, default=10)
    ap.add_argument('--test-problems', type=int, default=8)
    ap.add_argument('--samples', type=int, default=8)
    ap.add_argument('--max-pairs-per-question', type=int, default=2)
    ap.add_argument('--max-new-tokens', type=int, default=256)
    ap.add_argument('--temperature', type=float, default=0.85)
    ap.add_argument('--top-p', type=float, default=0.95)
    ap.add_argument('--features', type=int, default=6)
    ap.add_argument('--reg', type=float, default=0.15)
    ap.add_argument('--fewshot', type=int, default=2)
    ap.add_argument('--seed', type=int, default=123)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--device', choices=['auto','cuda','cpu'], default='auto')
    ap.add_argument('--samples-cache', default='qwen_quick_samples.json')
    ap.add_argument('--feature-cache', default='qwen_quick_features.json')
    ap.add_argument('--output', default='qwen_quick_results.json')
    ap.add_argument('--reuse-from', default='qwen_natural_samples.json',
                    help='Original 60/30 cached samples to reuse without overwriting')
    args = ap.parse_args()
    if not 3 <= args.features <= 10 or args.samples < 2 or args.train_problems < 2 or args.test_problems < 2:
        ap.error('Require 3<=features<=10, samples>=2, train/test problems>=2')
    if args.max_new_tokens < 32 or args.fewshot < 0:
        ap.error('Require max-new-tokens >= 32 and fewshot >= 0')

    try:
        import torch
        from datasets import load_dataset
        from transformers import AutoTokenizer, AutoModelForCausalLM
    except ImportError as e:
        raise ImportError('Install: python -m pip install -U torch transformers datasets scipy numpy') from e
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    device = 'cuda' if (args.device == 'auto' and torch.cuda.is_available()) else (
        'cpu' if args.device == 'auto' else args.device)
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')

    print('Loading actual GSM8K TRAIN/TEST splits ...', flush=True)
    dataset = load_dataset('openai/gsm8k', 'main')
    train = list(dataset['train']); test = list(dataset['test'])
    rng.shuffle(train); rng.shuffle(test)
    examples = train[:args.fewshot]
    raw_train = train[args.fewshot:args.fewshot+args.train_problems]
    raw_test = test[:args.test_problems]
    if len(raw_train) < args.train_problems or len(raw_test) < args.test_problems:
        raise ValueError('Not enough GSM8K problems')
    items = [('train', dict(e, id=i)) for i, e in enumerate(raw_train)] + [
             ('test', dict(e, id=i)) for i, e in enumerate(raw_test)]
    key_params = {k: getattr(args, k) for k in ('model', 'train_problems', 'test_problems',
        'samples', 'max_new_tokens', 'temperature', 'top_p', 'fewshot', 'seed')}
    cache_key = hashlib.sha256(json.dumps(key_params,sort_keys=True).encode()).hexdigest()

    # Safely copy cached items from the original 60/30 run into a NEW quick-run cache.
    # A cache-key check verifies that every generation parameter except the
    # number of questions is the same. Never modify the original cache.
    fast_cache = Path(args.samples_cache)
    previous_cache = Path(args.reuse_from)
    if not fast_cache.exists() and previous_cache.exists() and fast_cache != previous_cache:
        previous_params = dict(key_params)
        previous_params.update(train_problems=60, test_problems=30)
        previous_key = hashlib.sha256(json.dumps(
            previous_params, sort_keys=True).encode()).hexdigest()
        prev = json.loads(previous_cache.read_text())
        if prev.get('key') == previous_key:
            wanted = {f'{split}:{item["id"]}' for split, item in items}
            copied = {k: v for k, v in prev.get('rows', {}).items() if k in wanted}
            fast_cache.write_text(json.dumps({'key': cache_key, 'rows': copied}), encoding='utf-8')
            print(f'Reused {len(copied)} completed questions from {previous_cache} '
                  f'into {fast_cache}; original cache remains unchanged.', flush=True)
        else:
            print(f'WARNING: {previous_cache} has different sampling settings; '
                  'will not reuse its rows.', flush=True)
    print(f'Loading frozen {args.model} on {device} ...', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16 if device == 'cuda' else torch.float32
    ).to(device).eval()
    model.requires_grad_(False)
    print('Sampling Qwen naturally. Restarting uses cached samples.', flush=True)
    rows = generate_rows(model, tokenizer, items, examples, args.samples, args.temperature,
                         args.top_p, args.max_new_tokens, device, Path(args.samples_cache), cache_key)
    train_rows = [r for r in rows if r['split'] == 'train']
    test_rows = [r for r in rows if r['split'] == 'test']
    train_pairs = make_pairs(train_rows, args.max_pairs_per_question)
    test_pairs = make_pairs(test_rows, args.max_pairs_per_question)
    train_q = len(set(p['qid'] for p in train_pairs))
    test_q = len(set(p['qid'] for p in test_pairs))
    print('QUICK PILOT ONLY: limited question count; rankings are unstable.', flush=True)
    print(f'Natural mixed-answer questions: TRAIN={train_q}/{len(train_rows)} '
          f'({len(train_pairs)} pairs), TEST={test_q}/{len(test_rows)} '
          f'({len(test_pairs)} pairs)', flush=True)
    if train_q < 3 or test_q < 2:
        print('INSUFFICIENT MIXED-ANSWER QUESTIONS for a meaningful ranking test. '
              'Increase --train-problems, --test-problems or --samples. '
              'No accuracy claim should be made.', flush=True)
        return

    pair_indices = []
    indexed = {}
    for p in train_pairs + test_pairs:
        keys = []
        for label in ('good', 'bad'):
            candidate = p[label]
            rid = hashlib.sha256((p['qid'] + '\n' + candidate['text']).encode()).hexdigest()
            keys.append(rid)
            indexed[rid] = (p['prompt'], candidate)
        pair_indices.append((p['qid'], p['qid'].split(':')[0], keys[0], keys[1],
                             p['question'], p['good']['text'], p['bad']['text']))
    fcache = {'key': cache_key, 'results': {}}
    fpath = Path(args.feature_cache)
    if fpath.exists():
        fcache = json.loads(fpath.read_text())
        if fcache.get('key') != cache_key:
            raise RuntimeError(f'{fpath}: wrong generation configuration; select a new cache path')
    todo = [(key, val) for key, val in indexed.items() if key not in fcache['results']]
    print(f'Extracting hidden-state snapshots BEFORE final answers: {len(todo)} uncached traces', flush=True)
    for i, (key, (prompt, candidate)) in enumerate(todo, 1):
        fcache['results'][key] = extract_snapshot(model, tokenizer, prompt, candidate, device)
        if i % 10 == 0 or i == len(todo):
            print(f'  features {i}/{len(todo)}', flush=True)
            fpath.write_text(json.dumps(fcache), encoding='utf-8')

    rows_out = []
    for phase in ('half', 'prefinal'):
        training = [p for p in pair_indices if p[1] == 'train']
        testing = [p for p in pair_indices if p[1] == 'test']
        tr_good = np.asarray([fcache['results'][p[2]][phase] for p in training])
        tr_bad  = np.asarray([fcache['results'][p[3]][phase] for p in training])
        mapper = FeatureMap(args.features).fit(tr_good, tr_bad)
        fitted = {}
        for method in ('independent', 'pairwise', 'kpairwise'):
            fitted[method] = ContrastiveEnergy(args.features, method, args.reg).fit(
                mapper(tr_good), mapper(tr_bad))
        print(f'\n[{phase}] Selected dimensions: {mapper.dims.tolist()}', flush=True)
        by_question = defaultdict(lambda: defaultdict(list))
        examples_failed = []
        for p in testing:
            qid, _, gkey, bkey, question, good_text, bad_text = p
            gh, bh = fcache['results'][gkey], fcache['results'][bkey]
            gbit, bbit = mapper([gh[phase]])[0], mapper([bh[phase]])[0]
            measures = {
                'Qwen_mean_logprob': gh['mean_logprob_'+phase]-bh['mean_logprob_'+phase],
                'shorter_reason': bh['reason_tokens']-gh['reason_tokens'],
            }
            for method, estimator in fitted.items():
                measures[method] = float(estimator.score([gbit])[0]-estimator.score([bbit])[0])
            outcomes = {name: (1.0 if margin > 1e-8 else 0.0 if margin < -1e-8 else 0.5)
                        for name, margin in measures.items()}
            for name, value in outcomes.items():
                by_question[qid][name].append(value)
            if outcomes['pairwise'] == 0:
                examples_failed.append({'question': question,
                                        'pairwise_margin': round(measures['pairwise'], 5),
                                        'correct_response': good_text,
                                        'incorrect_response': bad_text})
            rows_out.append({'phase': phase, 'qid': qid, 'question': question,
                             'correct_text': good_text, 'incorrect_text': bad_text,
                             'margins': {k: round(float(v), 6) for k,v in measures.items()},
                             'wins': outcomes})
        method_names = list(next(iter(by_question.values())).keys())
        print(f'  Held-out questions containing BOTH answers: {len(by_question)}; '
              f'held-out correct/incorrect pairs: {len(testing)}')
        for method in method_names:
            per_q = [float(np.mean(stats[method])) for stats in by_question.values()]
            score = np.mean(per_q)
            ci = bootstrap_ci(per_q, args.seed)
            print(f'  {method:20}: paired ranking={score:.1%} '
                  f'(question-bootstrap 95% CI {ci[0]:.1%}..{ci[1]:.1%})', flush=True)
        gain_by_q = [float(np.mean(stats['pairwise'])-np.mean(stats['independent']))
                     for stats in by_question.values()]
        gain_ci = bootstrap_ci(gain_by_q, args.seed)
        print(f'  PAIRWISE - INDEPENDENT: {np.mean(gain_by_q):+.1%} '
              f'(95% question-bootstrap CI {gain_ci[0]:+.1%}..{gain_ci[1]:+.1%})')
        print('  Note: 50% = random ranking; ties count half. '
              'CIs include sampling uncertainty, not training uncertainty.')
        print('  Example failures, first 3:')
        for example in examples_failed[:3]:
            print('    QUESTION:', example['question'])
            print('    Pairwise margin:', example['pairwise_margin'])
            print('    CORRECT TEXT:', repr(example['correct_response'][:900]))
            print('    WRONG TEXT:', repr(example['incorrect_response'][:900]))

    result = {'config': vars(args), 'hypothesis': 'learn MaxEnt density ratio from natural Qwen successes/failures',
              'training_questions_with_both': train_q, 'testing_questions_with_both': test_q,
              'train_pairs': len(train_pairs), 'test_pairs': len(test_pairs),
              'items': rows_out,
              'notes': ['Qwen weights frozen',
                        'Correctness labels only check final numerical answer',
                        'No artificially corrupted solutions',
                        'No final answer text is fed to hidden-state feature extraction',
                        'Question-disjoint train/test split',
                        'Paired ranking applies only to mixed-outcome questions',
                        'No proof of improved decoding or frontier-model mechanism']}
    Path(args.output).write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('\nSaved:', args.output, flush=True)


if __name__ == '__main__':
    main()
