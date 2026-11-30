#!/usr/bin/env python3
"""Sequential sentence-by-sentence audit with a frozen Qwen2.5-0.5B.

Two modes:
  --input qwen_quick_results.json   Audit cached solution pairs (no new solutions).
  --question '...'                 Generate one new solution, then audit it.

The auditor sees the question, previously accepted sentences, and ONLY the
current sentence. Its A/B decision is scored twice with label mapping reversed.
On a rejected sentence the auditor stops: subsequent sentences depend on an
untrusted step. Gold answers and correct/wrong pair labels are NEVER shown to it.

Unlike our previous local-step scoring experiment, this script provides an
explicit running audit, an early stopping point, and an optional short critique
of the FIRST rejected sentence. It does not pretend that the small base model
is a reliable verifier. It does not alter network weights.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

# Break on line boundaries and conventional sentence boundaries.  Do NOT split
# decimals such as 0.75 or 131.25, or periods embedded in equations.
_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=(?:["“(]*[A-Z]|\d+\s*[.)]\s))')
_FINAL_OR_NEWQ = re.compile(r'(?im)^\s*(?:Question\s*:|You are an AI assistant)')


def sentences(text: str, limit: int) -> list[str]:
    # If generation accidentally starts another question, exclude that text.
    m = _FINAL_OR_NEWQ.search(text)
    if m:
        text = text[:m.start()]
    pieces = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r'^\s*(?:\d+[.)]|[-*])\s+', '', line)
        pieces.extend(s.strip() for s in _SENT_SPLIT.split(line) if s.strip())
    return pieces[:limit]


# The few-shot examples contain both mathematical errors and semantic errors,
# and NEVER include the answers to the evaluated questions.
_DEMOS = [
    ("Maya has 7 apples and gives 2 away. How many remain?", "(none)",
     "Maya has 7 - 2 = 5 apples left.", True),
    ("Maya has 7 apples and gives 2 away. How many remain?", "(none)",
     "Maya has 7 + 2 = 9 apples left.", False),
    ("A box has 40 candies. A child eats 20% of them. How many are left?", "(none)",
     "Twenty percent of 40 is 40 * 0.2 = 8 candies.", True),
    ("A box has 40 candies. A child eats 20% of them. How many are left?", "(none)",
     "Twenty percent of 40 is 20 * 0.2 = 4 candies.", False),
    ("A loan earns $10 simple interest every year for 3 years. What is the total interest?", "(none)",
     "The interest over 3 years is 10 * 3 = 30 dollars.", True),
    ("A loan earns $10 simple interest every year for 3 years. What is the total interest?", "(none)",
     "The interest over 3 years is 10 dollars.", False),
]


def prompt(question: str, accepted: list[str], sentence: str,
           valid_is_a: bool, context_chars: int) -> str:
    label_valid, label_invalid = ('A', 'B') if valid_is_a else ('B', 'A')
    prefix = (
        'Judge ONE new sentence in a solution to a word problem.\n'
        'VALID means its arithmetic and quantities follow from the original question '
        'and accepted earlier sentences. INVALID means it introduces an error.\n'
        'Do not assume the previous writer is correct. Judge only the new sentence.\n'
        f'Output {label_valid} for VALID and {label_invalid} for INVALID.\n\n'
    )
    for q, earlier, step, is_valid in _DEMOS:
        prefix += (f'Question: {q}\nPreviously accepted: {earlier}\n'
                   f'New sentence: {step}\nVerdict: '
                   f'{label_valid if is_valid else label_invalid}\n\n')
    history = ' '.join(accepted)[-context_chars:] if accepted else '(none)'
    return (prefix + f'Question: {question}\nPreviously accepted: {history}\n'
            f'New sentence: {sentence}\nVerdict:')


def logp_continuation(model, tokenizer, prefix: str, completion: str, device: str) -> float:
    """Score full completion; supports multi-token A/B labels. No generation."""
    import torch
    ids = tokenizer(prefix, return_tensors='pt', add_special_tokens=False).input_ids.to(device)
    tail = tokenizer(completion, return_tensors='pt', add_special_tokens=False).input_ids.to(device)
    full = torch.cat([ids, tail], dim=1)
    with torch.inference_mode():
        logits = model(full, use_cache=False).logits[0, ids.shape[1]-1:-1].float()
        lp = torch.log_softmax(logits, dim=-1)
        tokens = tail[0, :]
        score = lp.gather(1, tokens.unsqueeze(1)).sum().item()
    return float(score)


def verdict_margin(model, tokenizer, question, history, sentence, device, context_chars):
    # Two presentations reverse which letter means VALID. This compensates
    # approximately for prior preference for A or B, though isn't foolproof.
    p1 = prompt(question, history, sentence, True, context_chars)
    p2 = prompt(question, history, sentence, False, context_chars)
    m1 = logp_continuation(model, tokenizer, p1, ' A', device) - logp_continuation(model, tokenizer, p1, ' B', device)
    m2 = logp_continuation(model, tokenizer, p2, ' B', device) - logp_continuation(model, tokenizer, p2, ' A', device)
    return (m1+m2)/2., m1, m2


def short_explanation(model, tokenizer, question, accepted, sentence, device, tokens):
    import torch
    q = ('Explain whether the new sentence follows from the problem. '
         'If wrong, name the first concrete error, without changing the question.\n'
         f'Question: {question}\nEarlier accepted sentences: {" ".join(accepted)[-700:] or "(none)"}\n'
         f'New sentence: {sentence}\nSpecific error:')
    ids = tokenizer(q, return_tensors='pt', add_special_tokens=False).input_ids.to(device)
    with torch.inference_mode():
        output = model.generate(ids, max_new_tokens=tokens, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(output[0, ids.shape[1]:], skip_special_tokens=True).strip()


def audit(model, tokenizer, question, solution, args, device):
    chunks = sentences(solution, args.max_sentences)
    accepted, checks = [], []
    for n, sentence in enumerate(chunks, 1):
        margin, ma, mb = verdict_margin(model, tokenizer, question, accepted,
                                       sentence, device, args.context_chars)
        # Conservative threshold: only flag when confident enough; threshold is
        # in log-likelihood margin units, not a calibrated error probability.
        flagged = margin < -args.threshold
        rec = {'n': n, 'sentence': sentence, 'margin_valid_minus_invalid': round(margin, 5),
               'mapping_valid_A_margin': round(ma, 5),
               'mapping_valid_B_margin': round(mb, 5),
               'verdict': 'SUSPECT' if flagged else 'ACCEPT',
               'order_agrees': (ma > 0) == (mb > 0)}
        if flagged and args.explain:
            rec['explanation_unverified'] = short_explanation(
                model, tokenizer, question, accepted, sentence, device, args.explain_tokens)
        checks.append(rec)
        if flagged and args.stop_on_flag:
            break
        if not flagged:
            accepted.append(sentence)
    rejected = next((r for r in checks if r['verdict']=='SUSPECT'), None)
    return {'sentence_count': len(chunks), 'checked': len(checks),
            'flagged': rejected is not None,
            'first_flag': rejected['n'] if rejected else None,
            'minimum_margin': min((r['margin_valid_minus_invalid'] for r in checks), default=0.),
            'mean_margin': sum(r['margin_valid_minus_invalid'] for r in checks)/len(checks) if checks else 0.,
            'checks': checks, 'text': solution}


def get_cached_rows(input_path, phase, pairs):
    obj = json.loads(Path(input_path).read_text(encoding='utf-8'))
    unique, seen_questions, extra = [], set(), []
    for r in obj.get('items', []):
        if r.get('phase') != phase:
            continue
        if not all(k in r for k in ('question', 'correct_text', 'incorrect_text', 'qid')):
            continue
        row_key = (r['qid'], r['correct_text'], r['incorrect_text'])
        if any(row_key == e[0] for e in unique) or any(row_key == e[0] for e in extra):
            continue
        entry = (row_key, r)
        (unique if r['qid'] not in seen_questions else extra).append(entry)
        seen_questions.add(r['qid'])
    output = [r for _, r in (unique + extra)]
    return output[:pairs] if pairs else output


def generate_answer(model, tokenizer, question, device, max_new_tokens):
    import torch
    # Base Qwen: plain in-context prompt rather than chat template.
    p = ('Solve the problem. Show the reasoning in complete sentences. '
         'End with a single line "Final answer: <number>".\n\n'
         'Question: Maya has 7 apples and gives away 2. How many remain?\n'
         'Solution: Maya starts with 7 apples. Giving away 2 leaves 7 - 2 = 5.\n'
         'Final answer: 5\n\n'
         'Question: There are 4 bags with 3 marbles each. How many marbles?\n'
         'Solution: Each bag has 3 marbles. Four bags contain 4 * 3 = 12 marbles.\n'
         'Final answer: 12\n\n'
         f'Question: {question}\nSolution:')
    ids = tokenizer(p, return_tensors='pt', add_special_tokens=False).input_ids.to(device)
    with torch.inference_mode():
        output = model.generate(ids, do_sample=False, max_new_tokens=max_new_tokens,
                                pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(output[0, ids.shape[1]:], skip_special_tokens=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--input', help='Existing qwen_quick_results.json (cached solution pairs)')
    source.add_argument('--question', help='Generate a fresh answer to this question and audit it')
    p.add_argument('--model', default='Qwen/Qwen2.5-0.5B')
    p.add_argument('--phase', choices=['half', 'prefinal'], default='half')
    p.add_argument('--pairs', type=int, default=4, help='0 means all cached pairs')
    p.add_argument('--max-sentences', type=int, default=12)
    p.add_argument('--context-chars', type=int, default=1600)
    p.add_argument('--threshold', type=float, default=0.0,
                   help='Flag step if VALID-INVALID margin is below -threshold')
    p.add_argument('--stop-on-flag', action='store_true',
                   help='Stop checking at the first suspected error')
    p.add_argument('--explain', action='store_true', help='Generate an UNVERIFIED critique for first flagged step')
    p.add_argument('--explain-tokens', type=int, default=48)
    p.add_argument('--max-new-tokens', type=int, default=220,
                   help='Only for new-answer generation')
    p.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--output', default='qwen_sentence_audit_results.json')
    args = p.parse_args()
    if args.max_sentences <= 0 or args.context_chars < 200:
        p.error('max-sentences must be positive and context-chars >= 200')
    if args.threshold < 0:
        p.error('--threshold must be nonnegative')
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(args.threads)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    print(f'Loading frozen {args.model} on {device} ...', flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.float16 if device=='cuda' else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
    model.requires_grad_(False)
    if args.input:
        rows = get_cached_rows(args.input, args.phase, args.pairs)
        if not rows:
            raise RuntimeError('No cached pairs; check --input and --phase')
        print(f'Loaded {len(rows)} pairs. Judge never receives correct/wrong labels.', flush=True)
    else:
        rows = [{'qid': 'new', 'question': args.question,
                 'generated_text': generate_answer(model, tok, args.question, device, args.max_new_tokens)}]
    records = []
    for i, row in enumerate(rows, 1):
        print(f'\n[{i}/{len(rows)}] QUESTION: {row["question"]}', flush=True)
        choices = ([('candidate_A', row['correct_text']), ('candidate_B', row['incorrect_text'])]
                   if args.input else [('generated_answer', row['generated_text'])])
        entry = {'qid': row['qid'], 'question': row['question'], 'candidates': {}}
        for label, text in choices:
            begin = time.monotonic()
            result = audit(model, tok, row['question'], text, args, device)
            result['elapsed_seconds'] = round(time.monotonic()-begin, 2)
            entry['candidates'][label] = result
            print(f'  {label}: {result["checked"]}/{result["sentence_count"]} checked, '
                  f'first_flag={result["first_flag"]}, min_margin={result["minimum_margin"]:+.3f}', flush=True)
            for check in result['checks']:
                print(f'    [{check["n"]}] {check["verdict"]:<7s} '
                      f'({check["margin_valid_minus_invalid"]:+.2f}; order_agrees={check["order_agrees"]}) '
                      f'{check["sentence"][:170]}', flush=True)
                if check.get('explanation_unverified'):
                    print('        UNVERIFIED EXPLANATION: '+check['explanation_unverified'][:250], flush=True)
        if args.input:
            good=entry['candidates']['candidate_A']; bad=entry['candidates']['candidate_B']
            entry['evaluation_only'] = {'A_is_correct': True, 'B_is_correct': False,
                'baseline_mean_logp_margin': row.get('margins',{}).get('Qwen_mean_logprob'),
                'judge_margin_A_minus_B': round(good['minimum_margin']-bad['minimum_margin'], 5)}
            print(f'  Evaluator: correct-minus-wrong weakest-step margin '
                  f'{good["minimum_margin"]-bad["minimum_margin"]:+.3f}', flush=True)
        records.append(entry)
        Path(args.output).write_text(json.dumps({'settings': vars(args), 'results':records}, indent=2), encoding='utf-8')
    if args.input:
        n=len(records)
        won=sum(x['evaluation_only']['judge_margin_A_minus_B']>1e-7 for x in records)
        tie=sum(abs(x['evaluation_only']['judge_margin_A_minus_B'])<=1e-7 for x in records)
        print(f'\nPilot weakest-step pair ranking (one pair/question prioritized): '
              f'{(won+0.5*tie)/n:.1%} over {n} cached pairs. '
              'Only a small matched-pair diagnostic, NOT end-to-end accuracy.', flush=True)
    print('Saved:', args.output, flush=True)


if __name__=='__main__':
    main()
