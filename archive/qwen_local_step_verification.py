#!/usr/bin/env python3
"""Inference-only, local step verification on frozen Qwen/Qwen2.5-0.5B.

Uses the existing qwen_quick_results.json from qwen_energy_rank_quick.py.
No new solutions or gold answers are shown to the verifier.

Compares, on the SAME held-out matched correct/incorrect solution pairs:
  1) Original model mean log-probability (from cache).
  2) Exact, conservative arithmetic-equation checking (no model calls).
  3) Frozen Qwen judging EACH reasoning step *in context*, with swapped
     A/B label order to reduce answer-label bias. Steps before 'Final answer'
     are included; the final answer line is NOT supplied to the judge.
  4) A simple hybrid (fixed coefficient) combining original likelihood with
     local Qwen step scores. This hybrid is exploratory, not optimized.

The pair's correct/wrong labels are used solely for evaluating whether
scores rank the correct response higher. It is not a deployment benchmark:
we are selecting between preidentified correct-vs-wrong pairs.

Usage:
 python qwen_local_step_verification.py --input qwen_quick_results.json --pairs 4
 python qwen_local_step_verification.py --input qwen_quick_results.json --pairs 0

Requirements: torch transformers
"""
import argparse
import ast
import hashlib
import json
import math
import operator
import re
import time
from collections import defaultdict
from pathlib import Path

FINAL_ANSWER = re.compile(r'(?im)^\s*final\s+answer\s*:')
EQUAL_NUMBER = re.compile(r'=\s*\$?\s*(-?[\d,]+(?:\.\d+)?)\b')
# Only grab an end-of-text expression consisting of arithmetic symbols.
END_EXPRESSION = re.compile(r'([0-9$(),.\t +*/×x%\-]+)$')
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv}


def safe_arithmetic(expr):
    expr = expr.strip().strip('.;:, ')
    expr = expr.replace('$', '').replace(',', '').replace('×', '*')
    expr = re.sub(r'(?<=\d)\s*[xX]\s*(?=\d|\()', '*', expr)
    expr = re.sub(r'(?<=\d)%', '/100', expr)
    if not expr or len(expr) > 120 or not re.search(r'[-+*/]', expr):
        return None
    try:
        root = ast.parse(expr, mode='eval')
    except SyntaxError:
        return None

    def ev(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return (-1 if isinstance(node.op, ast.USub) else 1) * ev(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Div) and abs(b) < 1e-12:
                raise ValueError('division by zero')
            return OPS[type(node.op)](a, b)
        raise ValueError('unsupported expression')

    try:
        ans = ev(root.body)
        return float(ans) if math.isfinite(ans) and abs(ans) <= 1e12 else None
    except (ValueError, OverflowError, ZeroDivisionError):
        return None


def arithmetic_checks(text):
    """Check only explicit numeric equalities. Does NOT verify word-problem semantics."""
    checks = []
    # Sequential search allows expressions such as I = 300 * 3/4 * 3 = 675.
    for match in EQUAL_NUMBER.finditer(text):
        prefix = text[:match.start()]
        # A preceding '=' is a delimiter for chained equalities.
        fragment = prefix.rsplit('=', 1)[-1]
        ending = END_EXPRESSION.search(fragment)
        if not ending:
            continue
        left = ending.group(1).strip()
        val = safe_arithmetic(left)
        if val is None:
            continue
        try:
            declared = float(match.group(1).replace(',', ''))
        except ValueError:
            continue
        valid = math.isclose(val, declared, abs_tol=1e-6, rel_tol=1e-5)
        checks.append({'expression': left, 'claimed': declared,
                       'calculated': round(val, 9), 'valid': valid})
    return checks


def steps_before_final(text, max_steps=8):
    prior = FINAL_ANSWER.split(text, maxsplit=1)[0]
    prior = re.split(r'(?im)^\s*question\s*:', prior, maxsplit=1)[0]
    # Split on line breaks and sentence boundaries that precede uppercase words.
    pieces = []
    for line in prior.splitlines():
        line = re.sub(r'^\s*(?:\d+[.)]|[-*])\s+', '', line.strip())
        if not line:
            continue
        pieces.extend(re.split(r'(?<=[.!?])\s+(?=[A-Z])', line))
    pieces = [p.strip() for p in pieces if len(p.strip()) >= 8]
    # Evaluate each actual step where possible rather than just a summary.
    return pieces[:max_steps]


def read_pairs(path, phase, limit):
    obj = json.loads(Path(path).read_text(encoding='utf-8'))
    unique = {}
    for r in obj.get('items', []):
        if r.get('phase') != phase:
            continue
        k = (r['qid'], r['correct_text'], r['incorrect_text'])
        unique[k] = r
    rows = list(unique.values())
    selected, extras, seen = [], [], set()
    for r in rows:
        (selected if r['qid'] not in seen else extras).append(r)
        seen.add(r['qid'])
    ordered = selected + extras
    return ordered[:limit] if limit > 0 else ordered


DEMO = [
    ('Maya has 7 apples and gives 2 away. How many remain?', '',
     '7 - 2 = 5, so 5 apples remain.', True),
    ('Maya has 7 apples and gives 2 away. How many remain?', '',
     '7 + 2 = 9, so 9 apples remain.', False),
    ('Ten candies are divided equally among five children. How many each?', '',
     '10 / 5 = 2 candies per child.', True),
    ('Ten candies are divided equally among five children. How many each?', '',
     '10 / 5 = 5 candies per child.', False),
]


def step_prompt(question, previous, step, label_a_is_valid):
    mapping = ('A' if label_a_is_valid else 'B')
    other = ('B' if label_a_is_valid else 'A')
    intro = (
        'Judge whether a SINGLE reasoning step is supported by the word problem '
        'and preceding steps. Check arithmetic, quantities, and logical references. '
        'Do not solve a new problem.\n'
        f'Output {mapping} for VALID and {other} for INVALID.\n\n'
    )
    for q, prev, s, valid in DEMO:
        intro += (f'Question: {q}\nEarlier steps: {prev or "(none)"}\n'
                  f'Step: {s}\nLabel: {mapping if valid else other}\n\n')
    # Do not show the final answer or whether the complete solution was correct.
    previous = previous[-900:] or '(none)'
    return (intro + f'Question: {question[:650]}\nEarlier steps: {previous}\n'
            f'Step: {step[:450]}\nLabel:')


def label_margin(model, tokenizer, prompt, device):
    """Log p(' A' | prompt) minus log p(' B' | prompt)."""
    import torch
    ids = tokenizer(prompt, add_special_tokens=False, return_tensors='pt').input_ids.to(device)
    a = tokenizer.encode(' A', add_special_tokens=False)
    b = tokenizer.encode(' B', add_special_tokens=False)
    if len(a) != 1 or len(b) != 1:
        # General fallback: autoregressively score multi-token choices.
        def score(seq):
            full = torch.cat([ids, torch.tensor(seq, dtype=torch.long, device=device)[None]], dim=1)
            with torch.inference_mode():
                lg = model(full, use_cache=False).logits[0, ids.shape[1]-1:-1].float()
                return float(torch.log_softmax(lg, -1).gather(1,
                    torch.tensor(seq, dtype=torch.long, device=device)[:,None]).sum())
        return score(a)-score(b)
    with torch.inference_mode():
        logits = model(ids, use_cache=False).logits[0, -1].float()
    return float((logits[a[0]]-logits[b[0]]).item())


def local_qwen_scores(model, tokenizer, question, solution, max_steps, device, cache):
    steps = steps_before_final(solution, max_steps=max_steps)
    all_scores = []
    prior = []
    for step in steps:
        previous = ' '.join(prior)
        key = hashlib.sha256(json.dumps([question, previous, step], ensure_ascii=False).encode()).hexdigest()[:24]
        if key in cache:
            result = cache[key]
        else:
            # Symmetric A/B labeling controls for preference for letter A.
            m1 = label_margin(model, tokenizer, step_prompt(question, previous, step, True), device)
            m2 = label_margin(model, tokenizer, step_prompt(question, previous, step, False), device)
            margin = (m1 - m2)/2.0
            result = {'margin_valid_minus_invalid': round(margin, 6),
                      'A_valid_raw': round(m1, 6), 'B_valid_raw': round(m2, 6),
                      'step': step}
            cache[key] = result
        all_scores.append(result)
        prior.append(step)
    margins = [r['margin_valid_minus_invalid'] for r in all_scores]
    # Low-scoring steps are the potential weakest links in a proof.
    return {'steps': all_scores,
            'mean': sum(margins)/len(margins) if margins else 0.0,
            'worst': min(margins) if margins else 0.0,
            'count': len(margins)}


def arithmetic_summary(text):
    prefinal = FINAL_ANSWER.split(text, maxsplit=1)[0]
    checks = arithmetic_checks(prefinal)
    return {'checks': checks, 'checked': len(checks),
            'errors': sum(not r['valid'] for r in checks)}


def win(m, eps=1e-8):
    return 1.0 if m > eps else 0.0 if m < -eps else 0.5


def results_summary(rows):
    if not rows:
        return
    byq = defaultdict(list)
    for row in rows:
        byq[row['qid']].append(row)
    keys = ['original_logp', 'exact_arithmetic', 'local_qwen_mean',
            'local_qwen_worst', 'hybrid']
    print('\n======== MATCHED-PAIR RANKING (NO GOLD TO VERIFIER) ========')
    print(f'{len(rows)} pairs across {len(byq)} distinct questions')
    for name in keys:
        perq = [sum(win(r['margins'][name]) for r in rs)/len(rs) for rs in byq.values()]
        print(f'  {name:21s}: {sum(perq)/len(perq):.1%} '
              '(question-weighted; 50%=chance, ties=half)')
    print('NOTE: Candidate pairs were selected because one answer is correct and one wrong.')
    print('This measures ranking on available mixed-outcome questions, not end-to-end accuracy.')
    print('Local Qwen checks may be wrong; exact arithmetic checks cannot assess semantics.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', default='Qwen/Qwen2.5-0.5B')
    ap.add_argument('--input', default='qwen_quick_results.json')
    ap.add_argument('--phase', choices=['half','prefinal'], default='half')
    ap.add_argument('--pairs', type=int, default=4, help='0 means all cached test pairs')
    ap.add_argument('--max-steps', type=int, default=8)
    ap.add_argument('--alpha', type=float, default=0.1,
                    help='Exploratory fixed blend: original_logp + alpha*local_mean; NOT tuned')
    ap.add_argument('--output', default='qwen_local_step_results.json')
    ap.add_argument('--step-cache', default='qwen_local_step_cache.json')
    ap.add_argument('--global-results', default='qwen_contrastive_results.json',
                    help='Optional prior global-critique results for matched-pair comparison')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--device', choices=['auto','cuda','cpu'], default='auto')
    args = ap.parse_args()
    if args.max_steps < 1:
        ap.error('--max-steps must be positive')
    rows = read_pairs(args.input, args.phase, args.pairs)
    if not rows:
        raise ValueError('No held-out pairs found: check input and --phase')
    print(f'Loaded {len(rows)} cached pairs; will not generate new solutions.', flush=True)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(args.threads)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but is unavailable')
    print(f'Loading frozen {args.model} on {device} ...', flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16 if device=='cuda' else torch.float32,
    ).to(device).eval()
    model.requires_grad_(False)
    cache_path = Path(args.step_cache)
    cache_config = {'model':args.model, 'max_steps':args.max_steps,
                    'prompt_version': 'v1-sym-label'}
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding='utf-8'))
        if raw.get('config') != cache_config:
            raise ValueError('Existing step cache has different settings; change --step-cache')
        cache = raw.get('scores', {})
    else:
        cache = {}
    global_records = {}
    if Path(args.global_results).exists():
        for rec in json.loads(Path(args.global_results).read_text()).get('items',[]):
            global_records[rec['id']] = rec
    out = []
    for idx, row in enumerate(rows, 1):
        start = time.monotonic()
        q, good, bad = row['question'], row['correct_text'], row['incorrect_text']
        pair_id = hashlib.sha256((row['qid']+good+'\n'+bad).encode()).hexdigest()[:20]
        arithmetic_g = arithmetic_summary(good)
        arithmetic_b = arithmetic_summary(bad)
        # A penalty for invalid arithmetic, no reward for having more equations.
        arithmetic_margin = arithmetic_b['errors'] - arithmetic_g['errors']
        model_g = local_qwen_scores(model, tok, q, good, args.max_steps, device, cache)
        cache_path.write_text(json.dumps({'config': cache_config, 'scores': cache}, indent=2), encoding='utf-8')
        model_b = local_qwen_scores(model, tok, q, bad, args.max_steps, device, cache)
        cache_path.write_text(json.dumps({'config': cache_config, 'scores': cache}, indent=2), encoding='utf-8')
        original = float(row['margins']['Qwen_mean_logprob'])
        lm_mean = model_g['mean'] - model_b['mean']
        lm_worst = model_g['worst'] - model_b['worst']
        margins = {'original_logp': original,
                   'exact_arithmetic': float(arithmetic_margin),
                   'local_qwen_mean': float(lm_mean),
                   'local_qwen_worst': float(lm_worst),
                   'hybrid': original + args.alpha*lm_mean}
        rec = {'id': pair_id, 'qid':row['qid'], 'question':q,
               'solution_A':good, 'solution_B':bad,
               'note':'A correct and B wrong only for evaluation; verifier never sees these labels or gold',
               'arithmetic_A':arithmetic_g,'arithmetic_B':arithmetic_b,
               'local_qwen_A':model_g,'local_qwen_B':model_b,
               'margins':margins,'elapsed_seconds':round(time.monotonic()-start,2)}
        out.append(rec)
        Path(args.output).write_text(json.dumps({'config':vars(args), 'items':out}, indent=2), encoding='utf-8')
        print(f'\n[{idx}/{len(rows)}] {q[:108]}', flush=True)
        print(f'  Original logp={original:+.3f} | exact arithmetic={arithmetic_margin:+d} '
              f'| local mean={lm_mean:+.3f} | local worst={lm_worst:+.3f}', flush=True)
        print(f'  Checks A: {arithmetic_g["checked"]} equations, {arithmetic_g["errors"]} errors; '
              f'B: {arithmetic_b["checked"]} equations, {arithmetic_b["errors"]} errors', flush=True)
        for label, stats in [('A (actually correct)',model_g),('B (actually wrong)',model_b)]:
            weak = min(stats['steps'], key=lambda x:x['margin_valid_minus_invalid'], default=None)
            if weak:
                print(f'  Lowest-rated step of {label}: '
                      f'{weak["margin_valid_minus_invalid"]:+.2f} {weak["step"][:170]!r}', flush=True)
        if pair_id in global_records:
            gr=global_records[pair_id]['margins']
            print(f'  Previous global direct={gr["direct"]:+.3f} '
                  f'critique={gr["critique"]:+.3f} '
                  f'(same cached pair)', flush=True)
        print(f'  elapsed={rec["elapsed_seconds"]:.1f}s', flush=True)
    results_summary(out)
    common = [(x,global_records[x['id']]) for x in out if x['id'] in global_records]
    if common:
        print(f'\n======== SAME PAIRS ALSO IN GLOBAL-CRITIQUE CACHE: {len(common)} ========')
        for name in ('original_logp','local_qwen_mean','local_qwen_worst','hybrid'):
            print(f'  {name:21s}: '
                  f'{sum(win(x["margins"][name]) for x,_ in common)/len(common):.1%}')
        for name in ('direct','critique'):
            print(f'  global_{name:14s}: '
                  f'{sum(win(y["margins"][name]) for _,y in common)/len(common):.1%}')
    print('Saved:', args.output, flush=True)


if __name__ == '__main__':
    main()
