#!/usr/bin/env python3
"""Inference-only selective step refinement with a FROZEN Qwen2.5-0.5B.

We test these policies on the SAME independently generated initial answer:
  baseline            unchanged original answer
  sham_replay         restart after weakest ORIGINAL step (controls for restarting)
  always_refine       replace weakest step with Qwen's proposed revision, continue
  threshold_refine    replace iff original validity margin < threshold
  threshold_compare   replace iff triggered AND revised step scores better by delta

The verifier sees the problem, earlier reasoning, and ONE current reasoning
step; it does not see the gold answer. The revision prompt also sees no gold.
Gold from cached labelled solutions is used ONLY for offline evaluation.
No model weights are modified. No claim this implements Anthropic's methods.

Example:
  python qwen_selective_refinement.py --input qwen_quick_results.json \\
      --model Qwen/Qwen2.5-0.5B --questions 4 --threshold 0.20 \\
      --max-new-tokens 192 --threads 4

Standalone alternative:
  python qwen_selective_refinement.py --question '...?' --gold 975

Requirements: torch transformers; cached-pair mode uses qwen_quick_results.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

FINAL = re.compile(r'(?im)^\s*final\s+answer\s*:\s*([^\n]*)')
NUM = re.compile(r'(?<![\w.])-?\$?\s*\d[\d,]*(?:\.\d+)?')
SENTENCE = re.compile(r'(?<=[.!?])\s+(?=[\"\u201c(]*[A-Z])')
NEW_QUESTION = re.compile(r'(?im)^\s*(?:Question\s*:|You are an AI assistant)')


def parse_answer(text: str):
    """Conservative: only an explicit 'Final answer:' line counts."""
    m = FINAL.search(text)
    if m is None:
        return None
    num = NUM.search(m.group(1))
    if num is None:
        return None
    try:
        value = float(num.group().replace('$', '').replace(',', '').strip())
        return value if math.isfinite(value) else None
    except ValueError:
        return None


def strip_runaway(text: str):
    m = NEW_QUESTION.search(text)
    return text[:m.start()] if m else text


def reasoning_steps(text: str, max_steps: int):
    """Sentence/line chunks, EXCLUDING final-answer line and following text."""
    text = strip_runaway(text)
    m = FINAL.search(text)
    if m:
        text = text[:m.start()]
    pieces = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r'^\s*(?:[-*]|\d+[.)])\s+', '', line)
        pieces.extend(s.strip() for s in SENTENCE.split(line) if s.strip())
    return pieces[:max_steps]


def source_questions(path: str, count: int, phase: str):
    obj = json.loads(Path(path).read_text(encoding='utf-8'))
    seen = set()
    rows = []
    for r in obj.get('items', []):
        if r.get('phase') != phase or not all(k in r for k in ('question', 'correct_text')):
            continue
        question = r['question'].strip()
        if question in seen:
            continue
        seen.add(question)
        gold = parse_answer(r['correct_text'])
        if gold is None:
            continue
        rows.append({'question': question, 'gold_for_evaluation_only': gold,
                     'id': r.get('qid', hashlib.sha256(question.encode()).hexdigest()[:12])})
        if count > 0 and len(rows) >= count:
            break
    if not rows:
        raise RuntimeError('No distinct labelled questions found in input file. '
                           'Expected items with phase, question, correct_text.')
    return rows


def base_prompt(question: str):
    return (
        'Solve this word problem carefully. Show each reasoning step on its own line. '
        'End with exactly: Final answer: <number>\n\n'
        'Question: Maya has 7 apples and gives 2 away. How many remain?\n'
        'Solution:\nMaya has 7 - 2 = 5 apples left.\nFinal answer: 5\n\n'
        'Question: A box contains 4 bags with 3 marbles each. How many marbles?\n'
        'Solution:\nThere are 4 * 3 = 12 marbles.\nFinal answer: 12\n\n'
        f'Question: {question}\nSolution:\n'
    )


DEMOS = [
    ('Maya has 7 apples and gives away 2. How many remain?', '(none)',
     'Maya has 7 - 2 = 5 apples remaining.', True),
    ('Maya has 7 apples and gives away 2. How many remain?', '(none)',
     'Maya has 7 + 2 = 9 apples remaining.', False),
    ('A box contains 40 sweets. A child eats 20% of them. How many remain?', '(none)',
     'The child eats 40 * 0.2 = 8 sweets.', True),
    ('A box contains 40 sweets. A child eats 20% of them. How many remain?', '(none)',
     'The child eats 20 * 0.2 = 4 sweets.', False),
    ('A savings account earns 10 dollars simple interest per year for 3 years.', '(none)',
     'The total interest after three years is 10 * 3 = 30 dollars.', True),
    ('A savings account earns 10 dollars simple interest per year for 3 years.', '(none)',
     'The total interest after three years is 10 dollars.', False),
]


def check_prompt(question: str, prior: list[str], step: str, valid_is_a: bool,
                 context_chars: int):
    valid, invalid = ('A', 'B') if valid_is_a else ('B', 'A')
    parts = [
        'Judge whether ONE new reasoning statement is valid in context.\n'
        'A statement is VALID only if its operations and referenced quantities follow '
        'from the problem and the earlier reasoning, and its arithmetic is correct.\n'
        'A statement is INVALID if it introduces a false calculation or uses the wrong quantity.\n'
        f'Use {valid}=VALID, {invalid}=INVALID. Reply using the label only.\n\n'
    ]
    for q, prev, s, ok in DEMOS:
        parts.append(f'Question: {q}\nEarlier: {prev}\nStep: {s}\nVerdict: {valid if ok else invalid}\n\n')
    history = ' '.join(prior)[-context_chars:] if prior else '(none)'
    parts.append(f'Question: {question}\nEarlier: {history}\nStep: {step}\nVerdict:')
    return ''.join(parts)


def revision_prompt(question: str, prior: list[str], suspected: str, context_chars: int):
    history = ' '.join(prior)[-context_chars:] if prior else '(none)'
    return (
        'Rewrite ONLY the current reasoning step to make it mathematically and logically valid. '
        'Use the original question and earlier steps. Keep it unchanged if already valid. '
        'Return one revised statement only; do not give the final answer.\n\n'
        'Question: Maya has 7 apples and gives 2 away. How many remain?\n'
        'Earlier: (none)\n'
        'Current step: Maya has 7 + 2 = 9 apples.\n'
        'Revised step: Maya has 7 - 2 = 5 apples.\n\n'
        'Question: Joe has 40 cars and sells 20% of them. How many does he sell?\n'
        'Earlier: (none)\n'
        'Current step: Joe sells 20 * 0.2 = 4 cars.\n'
        'Revised step: Joe sells 40 * 0.2 = 8 cars.\n\n'
        f'Question: {question}\nEarlier: {history}\nCurrent step: {suspected}\nRevised step:'
    )


def tokenize(tok, s, device):
    return tok(s, return_tensors='pt', add_special_tokens=False).input_ids.to(device)


def logp_tail(model, tok, prompt: str, tail: str, device: str):
    import torch
    prefix = tokenize(tok, prompt, device)
    tail_ids = tokenize(tok, tail, device)
    if prefix.shape[1] < 1 or tail_ids.shape[1] < 1:
        raise RuntimeError('Empty tokenizer output')
    full = torch.cat((prefix, tail_ids), dim=1)
    with torch.inference_mode():
        logits = model(full, use_cache=False).logits[0, prefix.shape[1]-1:-1].float()
        lp = torch.log_softmax(logits, dim=-1)
    return lp.gather(1, tail_ids[0].unsqueeze(1)).sum().item()


def margin(model, tok, question, prior, step, device, context_chars):
    a = check_prompt(question, prior, step, True, context_chars)
    b = check_prompt(question, prior, step, False, context_chars)
    ma = logp_tail(model, tok, a, ' A', device) - logp_tail(model, tok, a, ' B', device)
    mb = logp_tail(model, tok, b, ' B', device) - logp_tail(model, tok, b, ' A', device)
    return {'mean': round((ma+mb)/2., 6), 'valid_is_A': round(ma, 6),
            'valid_is_B': round(mb, 6), 'orders_agree': (ma > 0) == (mb > 0)}


def generate(model, tok, prompt: str, device: str, max_tokens: int):
    import torch
    ids = tokenize(tok, prompt, device)
    with torch.inference_mode():
        out = model.generate(ids, do_sample=False, max_new_tokens=max_tokens,
                             pad_token_id=tok.eos_token_id,
                             eos_token_id=tok.eos_token_id)
    suffix = out[0, ids.shape[1]:]
    return tok.decode(suffix, skip_special_tokens=True), int(suffix.numel())


def clean_revised(text: str):
    text = strip_runaway(text).strip()
    text = re.split(r'(?im)^\s*(?:Earlier|Current step|Revised step|Final answer)\s*:', text)[0].strip()
    line = next((x.strip() for x in text.splitlines() if x.strip()), '')
    line = re.sub(r'^\s*(?:Revised step|Solution)\s*:\s*', '', line, flags=re.I).strip()
    return line[:400]


def continuation_prefix(question: str, prior: list[str], step: str):
    # EXACT same reconstruction for original-step and revised-step replay.
    return base_prompt(question) + '\n'.join(prior + [step]) + '\n'


def make_full_solution(prior, step, tail):
    return strip_runaway(('\n'.join(prior + [step]) + '\n' + tail)).strip()


def is_correct(text, gold):
    answer = parse_answer(text)
    return answer, (answer is not None and math.isclose(answer, gold, rel_tol=1e-8, abs_tol=1e-8))


def evaluate_one(model, tok, row, args, device):
    q = row['question']
    gold = row['gold_for_evaluation_only']  # Must not appear in any model prompt.
    started = time.monotonic()
    raw, baseline_tokens = generate(model, tok, base_prompt(q), device, args.max_new_tokens)
    original = strip_runaway(raw).strip()
    steps = reasoning_steps(original, args.max_steps)
    scored = []
    for i, step in enumerate(steps):
        entry = {'index': i+1, 'text': step,
                 'score': margin(model, tok, q, steps[:i], step, device, args.context_chars)}
        scored.append(entry)
    all_outputs = {'baseline': original}
    audit = {'steps': scored, 'weakest_index': None, 'triggered': False,
             'revision': '', 'revision_score': None, 'margin_gain': None,
             'changed_step': False, 'passes_comparison': False}
    counts = {'baseline_tokens': baseline_tokens, 'revision_tokens': 0,
              'sham_continuation_tokens': 0, 'revision_continuation_tokens': 0,
              'verification_steps': len(scored) + 0}
    if scored:
        weakest = min(scored, key=lambda r: r['score']['mean'])
        i = weakest['index'] - 1
        prior = steps[:i]
        old_step = steps[i]
        base_score = weakest['score']['mean']
        triggered = base_score < args.threshold
        audit.update({'weakest_index': i+1, 'weakest_step': old_step,
                      'weakest_margin': base_score, 'triggered': triggered})
        revision_text, nt = generate(model, tok, revision_prompt(
            q, prior, old_step, args.context_chars), device, args.max_revision_tokens)
        counts['revision_tokens'] = nt
        revised = clean_revised(revision_text)
        good_revision = bool(revised and revised != old_step and 'Question:' not in revised)
        audit['revision'] = revised
        audit['changed_step'] = good_revision
        if good_revision:
            new_score = margin(model, tok, q, prior, revised, device, args.context_chars)
            counts['verification_steps'] += 1
            gain = new_score['mean'] - base_score
            audit['revision_score'] = new_score
            audit['margin_gain'] = round(gain, 6)
            # Important: threshold is a log-likelihood MARGIN, not an error probability.
            audit['passes_comparison'] = gain > args.delta
        # Sham control: same reconstructed prefix, same token budget.
        sham_tail, st = generate(model, tok, continuation_prefix(
            q, prior, old_step), device, args.max_continuation_tokens)
        counts['sham_continuation_tokens'] = st
        all_outputs['sham_replay'] = make_full_solution(prior, old_step, sham_tail)
        if good_revision:
            revised_tail, rt = generate(model, tok, continuation_prefix(
                q, prior, revised), device, args.max_continuation_tokens)
            counts['revision_continuation_tokens'] = rt
            all_outputs['always_refine'] = make_full_solution(prior, revised, revised_tail)
        else:
            all_outputs['always_refine'] = original
        all_outputs['threshold_refine'] = (all_outputs['always_refine']
                                           if triggered else original)
        all_outputs['threshold_compare'] = (
            all_outputs['always_refine']
            if triggered and good_revision and audit['passes_comparison'] else original)
    else:
        for mode in ('sham_replay','always_refine','threshold_refine','threshold_compare'):
            all_outputs[mode] = original
    evals = {}
    for mode, text in all_outputs.items():
        answer, correct = is_correct(text, gold)
        evals[mode] = {'answer': answer, 'correct': bool(correct), 'text': text}
    return {'id':row['id'], 'question':q, 'gold_evaluation_only':gold,
            'audit':audit, 'outputs':evals, 'compute':counts,
            'elapsed_sec': round(time.monotonic()-started, 3)}


def print_result(r, number, total, full_text):
    q = r['question']
    print(f'\n[{number}/{total}] {q[:135]}', flush=True)
    a = r['audit']
    print(f'  gold={r["gold_evaluation_only"]:g} | steps_checked={len(a["steps"])} '
          f'| weakest={a["weakest_index"]} '
          f'| margin={a.get("weakest_margin",float("nan")):+.3f} '
          f'| triggered={a["triggered"]}', flush=True)
    if a['steps']:
        print('  weakest step:', a['weakest_step'], flush=True)
        print('  proposed    :', a['revision'] or '(empty)', flush=True)
        print('  changed     :', a['changed_step'], 'gain=',a['margin_gain'],
              'passes_comparison=',a['passes_comparison'], flush=True)
    for mode, v in r['outputs'].items():
        print(f'  {mode:18} answer={str(v["answer"]):>10} '
              f'correct={str(v["correct"]):5} '
              f'text_changed={v["text"]!=r["outputs"]["baseline"]["text"]}', flush=True)
        if full_text:
            print('    TEXT:', repr(v['text'][:1500]), flush=True)
    print('  elapsed:',r['elapsed_sec'],'sec', flush=True)


def summary(rows):
    print('\n========== END-TO-END RESULTS ==========')
    if not rows:
        return
    methods = tuple(rows[0]['outputs'])
    n = len(rows)
    base = sum(r['outputs']['baseline']['correct'] for r in rows)
    print(f'{n} independently evaluated problems | baseline {base}/{n}')
    for mode in methods:
        acc = sum(r['outputs'][mode]['correct'] for r in rows)
        fix = sum(not r['outputs']['baseline']['correct'] and r['outputs'][mode]['correct'] for r in rows)
        harm = sum(r['outputs']['baseline']['correct'] and not r['outputs'][mode]['correct'] for r in rows)
        dif = sum(r['outputs'][mode]['text'] != r['outputs']['baseline']['text'] for r in rows)
        print(f'  {mode:18} {acc}/{n} ({acc/n:.1%}) '
              f'wrong->right={fix}, right->wrong={harm}, changed_text={dif}')
    triggers = sum(r['audit']['triggered'] for r in rows)
    accepted = sum(r['audit']['triggered'] and r['audit']['changed_step']
                   and r['audit']['passes_comparison'] for r in rows)
    print(f'  trigger count={triggers}/{n}; comparison accepted={accepted}/{n}')
    print('Important: thresholds are NOT calibrated probabilities. '
          'This small test does not establish statistical superiority. '
          'Gold is used ONLY to evaluate outputs, never in prompts.')
    print('All strategies share a generated proposed revision to isolate the '
          'selection rule; method-by-method compute is not matched.')


def self_test():
    assert parse_answer('Final answer: $975 after 3 years.\n') == 975.0
    assert parse_answer('Final answer: 56') == 56.0
    assert parse_answer('123') is None
    assert reasoning_steps('One = 0.75.\nFinal answer: 3', 5) == ['One = 0.75.']
    assert len(reasoning_steps('A is true. Therefore B is true.\nFinal answer: 2', 5)) == 2
    assert clean_revised(' Step = 5\nQuestion: something') == 'Step = 5'
    print('Self-tests passed: parsing, splitting, revision cleanup.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    source = p.add_mutually_exclusive_group(required=False)
    source.add_argument('--input', default=None, help='qwen_quick_results.json')
    source.add_argument('--question', default=None, help='Single user question')
    p.add_argument('--gold', type=float, default=None, help='Gold number for --question (evaluation only)')
    p.add_argument('--phase', default='half', choices=['half','prefinal'])
    p.add_argument('--model', default='Qwen/Qwen2.5-0.5B')
    p.add_argument('--questions', type=int, default=4)
    p.add_argument('--threshold', type=float, default=0.20,
                   help='Trigger if validity log-likelihood margin falls BELOW this')
    p.add_argument('--delta', type=float, default=0.10,
                   help='Accept proposal in comparison policy only if margin gain exceeds this')
    p.add_argument('--max-steps', type=int, default=8)
    p.add_argument('--max-new-tokens', type=int, default=192)
    p.add_argument('--max-revision-tokens', type=int, default=55)
    p.add_argument('--max-continuation-tokens', type=int, default=128)
    p.add_argument('--context-chars', type=int, default=900)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--device', choices=['auto','cuda','cpu'], default='auto')
    p.add_argument('--output', default='qwen_selective_refinement_results.json')
    p.add_argument('--full-text', action='store_true', help='Print all solutions')
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test(); return
    if not args.input and not args.question:
        p.error('Pass --input qwen_quick_results.json or --question "..." --gold N')
    if args.question and args.gold is None:
        p.error('--question requires --gold to compute evaluation accuracy')
    if args.questions <= 0 or args.max_new_tokens <= 0 or args.max_revision_tokens <= 0:
        p.error('positive token and question budgets required')
    if args.question:
        source_rows = [{'id': hashlib.sha256(args.question.encode()).hexdigest()[:12],
                        'question': args.question, 'gold_for_evaluation_only': args.gold}]
    else:
        source_rows = source_questions(args.input, args.questions, args.phase)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(args.threads)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    print(f'Loading frozen {args.model} on {device}; {len(source_rows)} test questions', flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16 if device == 'cuda' else torch.float32,
    ).to(device).eval()
    model.requires_grad_(False)
    cfg = {'model':args.model, 'questions':source_rows,
           'threshold':args.threshold,'delta':args.delta,'max_steps':args.max_steps,
           'max_new_tokens':args.max_new_tokens,
           'max_revision_tokens':args.max_revision_tokens,
           'max_continuation_tokens':args.max_continuation_tokens,
           'context_chars':args.context_chars}
    key = hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    outpath = Path(args.output)
    result = {'key':key,'config':cfg,'items':[]}
    if outpath.exists():
        previous = json.loads(outpath.read_text(encoding='utf-8'))
        if previous.get('key') != key:
            raise RuntimeError(f'{outpath} exists with different settings. '
                               'Use --output NEW_FILENAME.json')
        result = previous
        print(f'Resuming {len(result["items"])} cached evaluations.', flush=True)
    done = {r['id'] for r in result['items']}
    for i,row in enumerate(source_rows,1):
        if row['id'] in done:
            continue
        r = evaluate_one(model, tok, row, args, device)
        result['items'].append(r)
        outpath.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
        print_result(r, i, len(source_rows), args.full_text)
    summary(result['items'])
    print('Saved:',outpath.resolve(), flush=True)


if __name__=='__main__':
    main()
