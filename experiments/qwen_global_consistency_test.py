#!/usr/bin/env python3
"""Inference-only GSM8K evaluation for Qwen3.

Compare:
  1. first sampled completion (one-shot)
  2. self-consistency: majority vote over the *same* N completions
  3. arithmetic-consistency weighted vote over those SAME N completions.

No train/test labels are seen by the model or the correction function.
The correction uses only explicit arithmetic equations in a candidate's reasoning.
This is a small, falsifiable experiment, not an established LLM improvement.

Install: pip install -U torch transformers accelerate datasets
Run: python qwen_global_consistency_test.py --questions 30 --samples 4
"""

import argparse
import json
import math
import random
import re
import statistics
import time
from collections import defaultdict, Counter
from pathlib import Path

# Matches basic numerical equalities written in the generated solution:
# e.g. "24 / 3 = 8", "7x6=42", "-4 + 7 = 3".
NUM = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
EQ = re.compile(rf"(?<![\w.])({NUM})\s*([+*/×÷x-])\s*({NUM})\s*=\s*({NUM})(?!\d)")
FINAL = re.compile(rf"####\s*\$?\s*({NUM})", re.I)
BOXED = re.compile(r"\\boxed\{\s*([^}]+)\s*\}")
LAST = re.compile(rf"(?<![\w.])({NUM})(?!\d)")


def number(s):
    try:
        return float(str(s).replace(',', '').replace('$', '').strip())
    except (ValueError, TypeError):
        return None


def answer_of(text):
    """Return the last explicit final answer; fallback to last number after </think>."""
    out = (text.rsplit('</think>', 1)[-1] if '</think>' in text
           else ('' if '<think>' in text else text))
    m = list(FINAL.finditer(out))
    if m:
        return number(m[-1].group(1)), '####'
    m = list(BOXED.finditer(out))
    if m:
        return number(m[-1].group(1)), 'boxed'
    # Last number is an imperfect fallback; report how frequently it is needed.
    m = list(LAST.finditer(out))
    if m:
        return number(m[-1].group(1)), 'fallback'
    return None, 'missing'


def key_of(x):
    if x is None or not math.isfinite(x):
        return None
    return round(x, 6)


def arithmetic_checks(text):
    """Verify only equations *explicitly written by the model*.

    The question/answer key is never passed to this function.
    A consistent yet irrelevant chain may still be incorrect.
    """
    good = 0
    bad = 0
    for match in EQ.finditer(text):
        a, operator, b, c = match.groups()
        a, b, c = map(number, (a, b, c))
        if any(v is None for v in (a, b, c)):
            continue
        try:
            expected = {
                '+': lambda: a + b,
                '-': lambda: a - b,
                '*': lambda: a * b,
                '×': lambda: a * b,
                'x': lambda: a * b,
                '/': lambda: a / b,
                '÷': lambda: a / b,
            }[operator]()
        except (ZeroDivisionError, OverflowError):
            bad += 1
            continue
        if math.isclose(expected, c, rel_tol=1e-5, abs_tol=1e-5):
            good += 1
        else:
            bad += 1
    return good, bad


def consistency_weight(text, lam=1.5):
    """A simple energy based on arithmetic mistakes, not ground truth.

    Zero equations -> weight 1 (neutral).
    Correct equations modestly boost the candidate; errors strongly penalize it.
    We cap the count to avoid rewarding endless long reasoning chains.
    """
    good, bad = arithmetic_checks(text)
    bonus = min(good, 4) / 4.0
    penalty = min(bad, 4)
    return math.exp(lam * (0.5 * bonus - penalty)), good, bad


def candidate_aggregation(candidates, lam=1.5):
    """Use no more Qwen calls for weighted vote than for ordinary voting."""
    answers = []
    weights = []
    stats = []
    for c in candidates:
        ans, extraction = answer_of(c)
        weight, good, bad = consistency_weight(c, lam)
        answers.append(key_of(ans))
        weights.append(weight)
        stats.append(dict(answer=ans, extraction=extraction, weight=weight,
                          arithmetic_correct=good, arithmetic_wrong=bad))

    def pick(weighted):
        votes = defaultdict(float)
        counts = Counter()
        for ans, weight in zip(answers, weights):
            if ans is not None:
                votes[ans] += weight if weighted else 1.0
                counts[ans] += 1
        if not votes:
            return None
        # Stable tie-breaking: first observed candidate, then larger vote.
        return max(votes, key=lambda k: (votes[k], counts[k], -answers.index(k)))

    return answers[0], pick(False), pick(True), stats


def paired_discordances(rows, a, b):
    aw = sum(bool(r[a]) and not bool(r[b]) for r in rows)
    bw = sum(bool(r[b]) and not bool(r[a]) for r in rows)
    n = aw + bw
    if n == 0:
        p = 1.0
    else:
        # Exact, two-sided binomial sign test of the discordant pairs.
        k = min(aw, bw)
        p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {'a_only_correct': aw, 'b_only_correct': bw, 'p_two_sided': p}


def self_test():
    assert answer_of('Compute 5+7=12.\\n#### 12')[0] == 12
    assert answer_of('<think>32</think> It is 41.\\n#### 41')[0] == 41
    assert arithmetic_checks('6 * 7 = 42; 10 / 2 = 6') == (1, 1)
    assert answer_of('<think>unfinished reasoning 123')[0] is None
    assert arithmetic_checks('100 + 21 = 121; 21-8=13') == (2, 0)
    assert arithmetic_checks('1,200 / 3 = 400') == (1, 0)
    cand = ['5+5=12.\\n#### 12', '5+5=10.\\n#### 10', '5+5=12.\\n#### 12']
    baseline, majority, corrected, detail = candidate_aggregation(cand, lam=2.5)
    assert (baseline, majority, corrected) == (12, 12, 10), (baseline, majority, corrected, detail)
    assert key_of(2.0) == 2.0
    print('PASS: parsing, arithmetic checks, and changed weighted decision.')


def run(args):
    try:
        import torch
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit('Install dependencies: pip install -U torch transformers accelerate datasets') from exc

    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA selected but no GPU detected. Use --device cpu.')
    print(f'Model: {args.model}, device={device}, thinking={args.thinking}')
    print('The test set labels are held out from inference and candidate reweighting.')
    print('Downloading a checkpoint/dataset requires internet on the machine running this script.')

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.float32 if device == 'cpu' else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    model = model.to(device).eval()

    ds = load_dataset('openai/gsm8k', 'main', split='test')
    # Reproducible, no selection based on model performance.
    ids = list(range(len(ds)))
    random.Random(args.seed).shuffle(ids)
    ids = ids[:args.questions]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if args.resume and out_path.exists():
        with out_path.open(encoding='utf-8') as f:
            for line in f:
                obj = json.loads(line)
                existing[obj['dataset_id']] = obj
    print(f'Testing {len(ids)} GSM8K questions; {args.samples} completions per question.')

    with out_path.open('a' if args.resume else 'w', encoding='utf-8') as out:
        for pos, idx in enumerate(ids, 1):
            if idx in existing:
                print(f'{pos}/{len(ids)} cached', flush=True)
                continue
            row = ds[idx]
            question = row['question']
            truth_match = FINAL.findall(row['answer'])
            if not truth_match:
                raise RuntimeError(f'Unexpected GSM8K format, row {idx}')
            truth = key_of(number(truth_match[-1]))

            prompt = ('Solve the following math word problem carefully. Show concise calculations '
                      'and put your final numeric answer on a new line in this exact format: '
                      '#### <number>\n\nProblem: ' + question)
            formatted = tokenizer.apply_chat_template(
                [{'role': 'user', 'content': prompt}], tokenize=False,
                add_generation_prompt=True, enable_thinking=args.thinking,
            )
            input_ids = tokenizer(formatted, return_tensors='pt').to(device)
            p_len = input_ids['input_ids'].shape[-1]
            completions = []
            token_counts = []
            started = time.perf_counter()
            for j in range(args.samples):
                torch.manual_seed(args.seed * 100000 + idx * 100 + j)
                with torch.inference_mode():
                    generated = model.generate(
                        **input_ids,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=True,
                        temperature=0.6 if args.thinking else 0.7,
                        top_p=0.95 if args.thinking else 0.8,
                        top_k=20,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                generated_ids = generated[0][p_len:]
                completions.append(tokenizer.decode(generated_ids, skip_special_tokens=False))
                token_counts.append(len(generated_ids))
            seconds = time.perf_counter() - started
            base, vote, corrected, details = candidate_aggregation(completions, args.lam)
            entry = dict(dataset_id=idx, question=question, ground_truth=truth,
                         baseline_prediction=base, majority_prediction=vote,
                         corrected_prediction=corrected,
                         baseline_correct=base == truth,
                         majority_correct=vote == truth,
                         corrected_correct=corrected == truth,
                         candidate_details=details, candidates=completions,
                         tokens_generated=sum(token_counts), seconds=seconds,
                         model=args.model, thinking=args.thinking,
                         n_candidates=args.samples, lambda_value=args.lam,
                         max_new_tokens=args.max_new_tokens, seed=args.seed)
            out.write(json.dumps(entry, ensure_ascii=False) + '\n')
            out.flush()
            print(f'{pos}/{len(ids)} | truth={truth} | 1-shot={base} | '
                  f'vote={vote} | correction={corrected} | {seconds:.1f}s', flush=True)

    rows = []
    with out_path.open(encoding='utf-8') as f:
        all_rows = {row['dataset_id']: row for line in f if (row := json.loads(line))}
    rows = [all_rows[idx] for idx in ids]
    n = len(rows)
    print('\n=== EVALUATION ===')
    for k in ['baseline', 'majority', 'corrected']:
        acc = sum(r[f'{k}_correct'] for r in rows) / n
        extracted = sum(r[f'{k}_prediction'] is not None for r in rows) / n
        print(f'{k:>11} accuracy: {acc:.1%} ({sum(r[f"{k}_correct"] for r in rows)}/{n}) '
              f'| answer extracted {extracted:.1%}')
    checked = sum(any(c['arithmetic_correct']+c['arithmetic_wrong'] > 0
                      for c in r['candidate_details']) for r in rows)
    changed = sum(r['majority_prediction'] != r['corrected_prediction'] for r in rows)
    fallback = sum(c['extraction'] == 'fallback'
                   for r in rows for c in r['candidate_details'])
    total_candidates = sum(len(r['candidate_details']) for r in rows)
    print(f'Questions with checkable equations: {checked}/{n}')
    print(f'Correction changed majority decision: {changed}/{n}')
    print(f'Candidate answers requiring unreliable last-number fallback: {fallback}/{total_candidates}')
    print('Majority vs corrected:', paired_discordances(rows, 'majority_correct', 'corrected_correct'))
    print('Baseline vs corrected:', paired_discordances(rows, 'baseline_correct', 'corrected_correct'))
    print('Average total generated tokens for majority and correction: ',
          round(statistics.mean(r['tokens_generated'] for r in rows)))
    print('Note: baseline uses one candidate; majority and correction use the SAME candidates.')
    print('Results: ', out_path.resolve())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', default='Qwen/Qwen3-0.6B')
    p.add_argument('--questions', type=int, default=30)
    p.add_argument('--samples', type=int, default=4)
    p.add_argument('--max-new-tokens', type=int, default=768)
    p.add_argument('--thinking', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--lambda', dest='lam', type=float, default=1.5)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--output', default='qwen_gsm8k_results.jsonl')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test()
    else:
        run(args)
