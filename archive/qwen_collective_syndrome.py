#!/usr/bin/env python3
"""Frozen Qwen: collective constraint/error-syndrome inference (exploratory).

Compare on the SAME original candidate pool:
  baseline:                first greedy answer
  majority:                majority vote over original completions
  static_constraints:      rank existing answers by independently generated equations
  adaptive_constraints:    request extra equations if evidence is weak, then rerank
  adaptive_repair:         allow a new answer ONLY if >=2 distinct prompts
                           yield equations agreeing on that answer
  budget_matched_majority: majority from original answers plus one extra
                           completion per generated equation (call-matched,
                           NOT necessarily FLOP/token-matched)

No gold answer is passed to generation, equation extraction, ranking or repair.
The arithmetic verifier checks equations only. It CANNOT establish that an
LLM-produced equation faithfully describes the original word problem.
Independent prompts can still make correlated semantic mistakes.

Use with frozen base Qwen/Qwen2.5-0.5B and qwen_quick_results.json:
    python qwen_collective_syndrome.py --input qwen_quick_results.json \\
        --questions 2 --samples 3 --checks 3 --adaptive-checks 2 --show-text

Sanity check without torch/transformers:
    python qwen_collective_syndrome.py --self-test
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
import math
import re
import time
from pathlib import Path

FINAL = re.compile(r"(?im)^\s*final\s+answer\s*:\s*([^\n]*)")
NUMBER = re.compile(r"(?<![\w.])-?\$?\s*\d[\d,]*(?:\.\d+)?")
LITERAL = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")
VALID_FORMULA = re.compile(r"^[\dXx\s.()+*/=\-]+$")


def numeric(s):
    try:
        v = float(str(s).replace('$', '').replace(',', '').strip())
        return v if math.isfinite(v) else None
    except (ValueError, TypeError, OverflowError):
        return None


def parse_answer(text):
    m = list(FINAL.finditer(text))
    if not m:
        return None
    n = NUMBER.search(m[-1].group(1))
    return numeric(n.group()) if n else None


def key(v):
    return None if v is None or not math.isfinite(v) else round(float(v), 6)


def correct(a, gold):
    return a is not None and math.isclose(a, gold, abs_tol=1e-6, rel_tol=1e-8)


def safe_eval_node(node, x, depth=0):
    """Tiny, bounded arithmetic language; NEVER use Python eval on model output."""
    if depth > 25:
        raise ValueError('expression too deep')
    if isinstance(node, ast.Expression):
        return safe_eval_node(node.body, x, depth + 1)
    if isinstance(node, ast.Name) and node.id == 'X':
        return float(x)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        v = float(node.value)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = safe_eval_node(node.operand, x, depth + 1)
        if isinstance(node.op, ast.USub):
            v = -v
    elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        a = safe_eval_node(node.left, x, depth + 1)
        b = safe_eval_node(node.right, x, depth + 1)
        if isinstance(node.op, ast.Add):
            v = a + b
        elif isinstance(node.op, ast.Sub):
            v = a - b
        elif isinstance(node.op, ast.Mult):
            v = a * b
        else:
            if abs(b) < 1e-12:
                raise ZeroDivisionError
            v = a / b
    else:
        raise ValueError('unsupported expression')
    if not math.isfinite(v) or abs(v) > 1e12:
        raise ValueError('unbounded numerical value')
    return v


def evaluate_eq(eq, x):
    lhs, rhs = eq.split('=', 1)
    a = safe_eval_node(ast.parse(lhs.strip(), mode='eval'), x)
    b = safe_eval_node(ast.parse(rhs.strip(), mode='eval'), x)
    return a, b, a - b


def satisfies(check, x):
    try:
        a, b, _ = evaluate_eq(check['equation'], x)
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
    except (SyntaxError, ValueError, OverflowError, ZeroDivisionError):
        return False


def linear_root(eq):
    """Detect an affine residual and recover its unique zero, no gold required."""
    try:
        r0 = evaluate_eq(eq, 0.)[2]
        r1 = evaluate_eq(eq, 1.)[2]
        r2 = evaluate_eq(eq, 2.)[2]
        rm1 = evaluate_eq(eq, -1.)[2]
        slope = r1-r0
        scale = max(1., abs(r0), abs(r1), abs(r2), abs(rm1))
        if abs(slope) <= 1e-10 * scale:
            return None
        if abs(r2-r1-slope) > 1e-7 * scale or abs(r0-rm1-slope) > 1e-7 * scale:
            return None
        root = -r0/slope
        if not math.isfinite(root) or abs(root) > 1e8:
            return None
        if not math.isclose(evaluate_eq(eq, root)[2], 0., abs_tol=1e-5, rel_tol=0.):
            return None
        return key(root)
    except (SyntaxError, ValueError, OverflowError, ZeroDivisionError):
        return None


def extract_check(raw, question, style):
    """Strictly parse a proposed constraint. Validate SYNTAX, not semantics."""
    line = raw.strip().splitlines()[0].strip() if raw.strip() else ''
    line = re.sub(r'^\s*(?:CHECK|Equation|Constraint)\s*:\s*', '', line, flags=re.I)
    line = line.strip().replace('×', '*').replace('÷', '/').replace('−', '-').replace('^', '**')
    line = line.replace('x', 'X') if 'x' in line and 'X' not in line else line
    line = line.rstrip('.; ')
    entry = {'style': style, 'raw': raw[:300], 'equation': None, 'root': None,
             'accepted': False, 'reason': ''}
    if len(line) > 130 or not VALID_FORMULA.fullmatch(line) or line.count('=') != 1:
        entry['reason'] = 'invalid format (requires one simple arithmetic equality)'
        return entry
    if len(re.findall(r'\bX\b', line)) == 0 and 'X' not in line:
        entry['reason'] = 'equation does not involve unknown X'
        return entry
    # Exclude answer disguised as an equation: 'X=56'. Require arithmetic
    # and at least two numeric operands. Also exclude self-evident tautologies.
    if not any(op in line for op in '+-*/') or len(LITERAL.findall(line)) < 2:
        entry['reason'] = 'no substantial mathematical relationship'
        return entry
    # An equation must overlap at least one explicitly stated number from the
    # question. This is only a weak anchor; it does not verify interpretation.
    qnums = {round(abs(float(v)), 6) for v in LITERAL.findall(question)}
    enums = {round(abs(float(v)), 6) for v in LITERAL.findall(line)}
    if not qnums.intersection(enums):
        entry['reason'] = 'no explicit numeric anchor from the question'
        return entry
    try:
        lhs, rhs = line.split('=', 1)
        ast.parse(lhs.strip(), mode='eval')
        ast.parse(rhs.strip(), mode='eval')
        # Test all branches in safe evaluator and check nontrivial dependence.
        for testx in (-1., 0., 1., 2.):
            evaluate_eq(line, testx)
        root = linear_root(line)
        if root is None:
            entry['reason'] = 'non-affine, singular, or tautological relationship'
            return entry
    except (SyntaxError, ValueError, OverflowError, ZeroDivisionError, TypeError):
        entry['reason'] = 'cannot safely evaluate relationship'
        return entry
    entry.update({'equation': line, 'root': root, 'accepted': True, 'reason': 'accepted'})
    return entry


def unique_checks(items):
    seen = set()
    result = []
    for c in items:
        if not c['accepted']:
            continue
        canon = re.sub(r'\s+', '', c['equation'])
        if canon not in seen:
            seen.add(canon)
            result.append(c)
    return result


def majority(answers):
    counts = Counter(a for a in answers if a is not None)
    if not counts:
        return None
    return max(counts, key=lambda a: (counts[a], -answers.index(a)))


def support_count(checks, value):
    return sum(satisfies(c, value) for c in checks) if value is not None else 0


def consensus_select(answers, checks, extras=()):
    """Only exact equation satisfaction is rewarded. No answer-key access."""
    initial = majority(answers)
    eligible = []
    for v in list(answers) + list(extras):
        if v is not None and v not in eligible:
            eligible.append(v)
    if len(checks) < 2 or not eligible:
        return initial, {'fallback': True, 'reason': 'fewer than 2 unique checks',
                         'support': {str(a): support_count(checks, a) for a in eligible}}
    counts = Counter(a for a in answers if a is not None)
    supports = {a: support_count(checks, a) for a in eligible}
    best_support = max(supports.values())
    if best_support == 0:
        return initial, {'fallback': True, 'reason': 'no candidate satisfies any check',
                         'support': {str(a): v for a, v in supports.items()}}
    choice = max(eligible, key=lambda a: (supports[a], counts[a], -eligible.index(a)))
    return choice, {'fallback': False, 'reason': 'highest count of satisfied constraints',
                    'support': {str(a): v for a, v in supports.items()}}


def admissible_roots(checks, min_styles=2, min_ratio=0.60):
    """A new value needs agreement of >=2 DIFFERENT prompting styles.

    Prompt diversity is not statistical independence; these can still be
    correlated hallucinations. The ratio is a heuristic, not calibration.
    """
    if len(checks) < 2:
        return []
    unique = sorted({c['root'] for c in checks if c['root'] is not None})
    roots = []
    for r in unique:
        consistent = [c for c in checks if satisfies(c, r)]
        if (len({c['style'] for c in consistent}) >= min_styles
                and len(consistent) / len(checks) >= min_ratio):
            roots.append(r)
    return roots


def should_request_more(answers, checks):
    if len(checks) < 2:
        return True, 'too few valid checks'
    current, _ = consensus_select(answers, checks)
    if current is None:
        return True, 'no usable candidate answers'
    if support_count(checks, current) / len(checks) < 0.67:
        return True, 'selected candidate fails several checks'
    valid_roots = admissible_roots(checks, min_ratio=0.51)
    if any(not math.isclose(r, current, abs_tol=1e-6, rel_tol=1e-8) for r in valid_roots):
        return True, 'constraint-derived value disagrees with candidates'
    distinct = sorted({a for a in answers if a is not None})
    if len(distinct) > 1:
        vals = sorted((support_count(checks, a) for a in distinct), reverse=True)
        if vals[0] - vals[1] < 1:
            return True, 'competing candidates have equal support'
    return False, 'sufficient consistent evidence'


BASE_DEMOS = (
    'Question: Lucia has 9 stickers and gives 4 away. How many remain?\n'
    'Solution:\nLucia has 9 - 4 = 5 stickers.\nFinal answer: 5\n\n'
    'Question: One crate holds 6 pears. How many pears in 5 crates?\n'
    'Solution:\nThere are 6 * 5 = 30 pears.\nFinal answer: 30\n\n'
)


def solution_prompt(question):
    return (
        'Solve the word problem. Show short calculations. End with exactly '
        '"Final answer: <number>" on its own line.\n\n'
        + BASE_DEMOS + f'Question: {question}\nSolution:\n'
    )


CHECK_DEMOS = {
    'reverse': (
        'Question: Sara has 9 stickers and gives 4 away. How many remain?\nCHECK: X + 4 = 9\n\n'
        'Question: A bus starts with 11 passengers. 3 get off. How many remain?\nCHECK: X + 3 = 11\n\n'
    ),
    'forward': (
        'Question: Sara has 9 stickers and gives 4 away. How many remain?\nCHECK: X = 9 - 4\n\n'
        'Question: A farmer harvests 7 baskets with 3 apples per basket, then eats 2 apples. How many remain?\nCHECK: X = 7 * 3 - 2\n\n'
    ),
    'balance': (
        'Question: Sara has 9 stickers and gives 4 away. How many remain?\nCHECK: X - 9 = 0 - 4\n\n'
        'Question: A box has 6 bags with 5 balls each. 4 balls are lost. How many are left?\nCHECK: X + 4 - 6 * 5 = 0\n\n'
    ),
    'inverse': (
        'Question: Sara has 9 stickers and gives 4 away. How many remain?\nCHECK: 9 = X + 4\n\n'
        'Question: There were 8 tables with 3 chairs each; 2 chairs broke. How many usable?\nCHECK: 8 * 3 = X + 2\n\n'
    ),
    'reconcile': (
        'Question: Sara has 9 stickers and gives 4 away. How many remain?\nCHECK: 4 + X = 9\n\n'
        'Question: A van carries 12 packages, loads 7 more, then unloads 3. How many?\nCHECK: X - 7 + 3 = 12\n\n'
    ),
}


def check_prompt(question, style):
    prefix = (
        'Translate the word problem into ONE arithmetic equation involving X, '
        'where X is the unknown final answer. Do NOT compute X or write a solution.\n'
        'Use only X, numbers, +, -, *, /, parentheses, and exactly one =.\n'
        'Include at least two numerical quantities; relate X back to givens.\n'
        'Return exactly one line beginning CHECK:.\n\n'
    )
    return prefix + CHECK_DEMOS[style] + f'Question: {question}\nCHECK:'


def generate(model, tok, text, device, sample, seed, tokens, stop_newline=False):
    import torch
    inp = tok(text, return_tensors='pt', add_special_tokens=False).input_ids.to(device)
    if sample:
        torch.manual_seed(int(seed))
        if device == 'cuda':
            torch.cuda.manual_seed_all(int(seed))
    end_ids = tok.eos_token_id
    if stop_newline:
        newline = tok('\n', add_special_tokens=False).input_ids
        if len(newline) == 1:
            end_ids = [tok.eos_token_id, newline[0]]
    kwargs = dict(max_new_tokens=tokens, do_sample=sample, pad_token_id=tok.eos_token_id,
                  eos_token_id=end_ids, use_cache=True)
    if sample:
        kwargs.update(temperature=0.75, top_p=0.95)
    with torch.inference_mode():
        out = model.generate(inp, **kwargs)
    suffix = out[0, inp.shape[1]:]
    return tok.decode(suffix, skip_special_tokens=True), {'prefill': int(inp.shape[1]),
                                                             'decoded': int(suffix.numel())}


def source_rows(path, count, phase):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    out, seen = [], set()
    for row in data.get('items', []):
        if row.get('phase') != phase or 'question' not in row or 'correct_text' not in row:
            continue
        q = row['question'].strip()
        if q in seen:
            continue
        seen.add(q)
        gold = parse_answer(row['correct_text'])
        if gold is None:
            continue
        out.append({'id': row.get('qid') or hashlib.sha256(q.encode()).hexdigest()[:12],
                    'question': q, 'gold_evaluation_only': gold})
        if count > 0 and len(out) >= count:
            break
    if not out:
        raise ValueError('No matched questions. Expected items: phase, question, correct_text.')
    return out


def evaluate_problem(row, model, tok, device, args, offset):
    # All model-facing functions receive *question only*: no reference to gold.
    q = row['question']
    all_calls = []
    start = time.monotonic()

    def call(prompt, tag, sampled, seed, cap, stop=False):
        output, cost = generate(model, tok, prompt, device, sampled, seed, cap, stop)
        all_calls.append({'purpose': tag, **cost})
        return output

    candidates = []
    for j in range(args.samples):
        out = call(solution_prompt(q), 'candidate', j > 0,
                   args.seed + offset * 10000 + j, args.max_new_tokens)
        # Trim hallucinated follow-on problems; explicit final line only.
        clipped = out.split('\nQuestion:', 1)[0].split('\nProblem:', 1)[0].strip()
        candidates.append({'text': clipped, 'answer': key(parse_answer(clipped))})
    answers = [c['answer'] for c in candidates]

    attempts = []
    styles = ('reverse', 'forward', 'balance')
    for j in range(args.checks):
        style = styles[j % len(styles)]
        raw = call(check_prompt(q, style), 'equation', j > 0,
                   args.seed + offset * 10000 + 100+j, args.max_check_tokens,
                   stop=True)
        attempts.append(extract_check(raw, q, style))
    initial_checks = unique_checks(attempts)
    static_value, static_debug = consensus_select(answers, initial_checks)
    static_roots = admissible_roots(initial_checks, min_ratio=args.min_root_support)
    static_repaired, _ = consensus_select(answers, initial_checks, static_roots)

    trigger, trigger_reason = should_request_more(answers, initial_checks)
    if trigger:
        extras = ('inverse', 'reconcile')
        for j in range(args.adaptive_checks):
            style = extras[j % len(extras)]
            raw = call(check_prompt(q, style), 'adaptive_equation', j > 0,
                       args.seed + offset * 10000 + 500+j, args.max_check_tokens,
                       stop=True)
            attempts.append(extract_check(raw, q, style))
    final_checks = unique_checks(attempts)
    adaptive, adaptive_debug = consensus_select(answers, final_checks)
    roots = admissible_roots(final_checks, min_ratio=args.min_root_support)
    repaired, repaired_debug = consensus_select(answers, final_checks, roots)

    # Control: an additional full solution for EACH attempted equation. Calls
    # are matched; note that total tokens and prefill differ by prompt type.
    vote_pool = list(answers)
    extra_solutions = []
    for j in range(len(attempts)):
        raw = call(solution_prompt(q), 'matched_vote_extra', True,
                   args.seed + offset * 10000 + 1000+j, args.max_new_tokens)
        val = key(parse_answer(raw))
        vote_pool.append(val)
        extra_solutions.append({'answer': val, 'text': raw[:900]})

    methods = {'baseline': answers[0], 'majority': majority(answers),
               'static_constraints': static_value, 'static_plus_roots': static_repaired,
               'adaptive_constraints': adaptive, 'adaptive_repair': repaired,
               'budget_matched_majority': majority(vote_pool)}
    result = {'id': row['id'], 'question': q, 'gold_evaluation_only': row['gold_evaluation_only'],
              'candidates': candidates, 'attempted_equations': attempts,
              'initial_valid': initial_checks, 'final_valid': final_checks,
              'extra_control_solutions': extra_solutions,
              'triggered': trigger, 'trigger_reason': trigger_reason,
              'admissible_roots_initial': static_roots, 'admissible_roots_final': roots,
              'static_debug': static_debug, 'adaptive_debug': adaptive_debug,
              'repair_debug': repaired_debug,
              'methods': {name: {'answer': val, 'correct': correct(val, row['gold_evaluation_only'])}
                          for name, val in methods.items()},
              'diagnostics_evaluation_only': {
                  'equations_satisfied_by_gold': sum(satisfies(c, row['gold_evaluation_only'])
                                                     for c in final_checks),
                  'equations_total': len(final_checks),
                  'equations_by_gold': [
                      {'equation': c['equation'], 'gold_satisfies': satisfies(c, row['gold_evaluation_only'])}
                      for c in final_checks
                  ]
              }, 'calls': all_calls, 'elapsed_sec': round(time.monotonic()-start, 2)}
    return result


def print_result(r, i, n, show_text=False):
    print(f'\n[{i}/{n}] {r["question"][:160]}', flush=True)
    print(f'  gold(evaluation only)={r["gold_evaluation_only"]} | '
          f'original answers={[c["answer"] for c in r["candidates"]]}', flush=True)
    print('  Independently prompted arithmetic checks (not verified against question semantics):', flush=True)
    for c in r['attempted_equations']:
        label = f'{c["equation"]} -> root {c["root"]}' if c['accepted'] else f'INVALID ({c["reason"]})'
        print(f'    {c["style"]:12} {label} | raw={c["raw"].strip()[:90]!r}', flush=True)
    print(f'  gold satisfies {r["diagnostics_evaluation_only"]["equations_satisfied_by_gold"]}/'
          f'{r["diagnostics_evaluation_only"]["equations_total"]} accepted checks (diagnostic only)', flush=True)
    print(f'  adaptive requested: {r["triggered"]} ({r["trigger_reason"]})'
          f' | admissible roots={r["admissible_roots_final"]}', flush=True)
    for j, c in enumerate(r['candidates'], 1):
        syndrome = ''.join('0' if satisfies(check, c['answer']) else '1'
                          for check in r['final_valid']) if c['answer'] is not None else 'missing answer'
        print(f'  candidate {j} syndrome (0=passes, 1=violates): {syndrome or "no valid checks"}',
              flush=True)
    for name, v in r['methods'].items():
        print(f'  {name:26} answer={str(v["answer"]):>10} correct={v["correct"]}', flush=True)
    if show_text:
        for j, c in enumerate(r['candidates'], 1):
            print(f'    candidate {j}: {c["text"][:1000]!r}', flush=True)
    spent = Counter(c['purpose'] for c in r['calls'])
    dec = sum(c['decoded'] for c in r['calls'])
    pre = sum(c['prefill'] for c in r['calls'])
    print(f'  calls={dict(spent)} generated_tokens={dec} prompt_tokens={pre} '
          f'elapsed={r["elapsed_sec"]:.1f}s', flush=True)


def print_summary(items):
    if not items:
        return
    print('\n========== COLLECTIVE-SYNDROME PILOT ==========')
    n = len(items)
    base = sum(r['methods']['baseline']['correct'] for r in items)
    print(f'{n} questions | baseline {base}/{n}')
    for name in items[0]['methods']:
        hit = sum(r['methods'][name]['correct'] for r in items)
        fixed = sum(not r['methods']['baseline']['correct'] and r['methods'][name]['correct']
                    for r in items)
        harmed = sum(r['methods']['baseline']['correct'] and not r['methods'][name]['correct']
                     for r in items)
        print(f'  {name:26} {hit}/{n} ({100*hit/n:.1f}%)'
              f'  wrong->right={fixed} right->wrong={harmed}')
    valid = sum(len(r['final_valid']) for r in items)
    faithful = sum(r['diagnostics_evaluation_only']['equations_satisfied_by_gold'] for r in items)
    print(f'  generated checks satisfied by gold (post-hoc only): {faithful}/{valid}'
          f' | adaptive triggers={sum(r["triggered"] for r in items)}/{n}')
    print('  IMPORTANT: equation extraction is NOT truth verification; correlated false '
          'constraints can appear consistent. Additional voting is call-matched, '
          'not exact compute-matched. No novelty or accuracy claim from a small pilot.')


def self_test():
    q = 'There are 9 stickers, and 4 are given away.'
    c = extract_check(' X + 4 = 9\n', q, 'reverse')
    assert c['accepted'] and c['root'] == 5. and satisfies(c, 5.) and not satisfies(c, 7.)
    c2 = extract_check('CHECK: X = 9 - 4', q, 'forward')
    assert c2['accepted'] and c2['root'] == 5.
    assert admissible_roots([c, c2], min_ratio=.60) == [5.]
    assert not extract_check('CHECK: X = 5', q, 'forward')['accepted']
    assert not extract_check('CHECK: X + 4 = X + 4', q, 'reverse')['accepted']
    assert extract_check('CHECK: X + 4 = 20', q, 'reverse')['accepted']  # Semantically false!
    a, debug = consensus_select([7., 5., 7.], [c, c2])
    assert a == 5., (a, debug)
    false_check = extract_check('CHECK: X + 4 = 20', q, 'inverse')
    assert not satisfies(false_check, 5.)
    false_check_2 = extract_check('CHECK: X = 20 - 4', q, 'forward')
    assert false_check_2['accepted']
    assert admissible_roots([false_check, false_check_2], min_ratio=.60) == [16.]
    assert not satisfies(false_check_2, 5.)  # Correlated false witnesses can 'repair' wrongly.
    assert safe_eval_node(ast.parse('X+5*2', mode='eval'), 3.) == 13.
    try:
        safe_eval_node(ast.parse('__import__("os").system("true")', mode='eval'), 5.)
        raise AssertionError('Unsafe expression was allowed')
    except ValueError:
        pass
    assert parse_answer('Step.\nFinal answer: $1,234 after 3 years') == 1234.
    assert parse_answer('Some steps but no answer') is None
    assert majority([5., 7., 7., 5.]) == 5.  # first occurrence tie-break
    trig, _ = should_request_more([7., 5.], [c, c2]); assert not trig
    print('PASS: safe arithmetic, parser, anchoring, root consensus, false constraint control, voting.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    src = p.add_mutually_exclusive_group()
    src.add_argument('--input', default=None, help='Path to existing qwen_quick_results.json')
    src.add_argument('--question', default=None, help='One question for ad hoc test')
    p.add_argument('--gold', type=float, default=None, help='Optional numeric gold, evaluation ONLY')
    p.add_argument('--phase', choices=('half','prefinal'), default='half')
    p.add_argument('--model', default='Qwen/Qwen2.5-0.5B')
    p.add_argument('--questions', type=int, default=2)
    p.add_argument('--samples', type=int, default=3)
    p.add_argument('--checks', type=int, default=3)
    p.add_argument('--adaptive-checks', type=int, default=2)
    p.add_argument('--min-root-support', type=float, default=0.60)
    p.add_argument('--max-new-tokens', type=int, default=160)
    p.add_argument('--max-check-tokens', type=int, default=48)
    p.add_argument('--seed', type=int, default=20261122)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--device', choices=('auto','cuda','cpu'), default='auto')
    p.add_argument('--output', default='qwen_collective_syndrome_results.json')
    p.add_argument('--show-text', action='store_true')
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test(); return
    if not args.input and not args.question:
        p.error('Supply --input qwen_quick_results.json OR --question "..." --gold N')
    if args.question and args.gold is None:
        p.error('Please supply --gold with --question to report accuracy')
    if args.samples < 2 or args.checks < 2 or args.adaptive_checks < 0:
        p.error('--samples>=2, --checks>=2, --adaptive-checks>=0 required')
    if not 0.5 <= args.min_root_support <= 1.: 
        p.error('min-root-support must be between 0.5 and 1.0')
    if args.question:
        rows = [{'id': hashlib.sha256(args.question.encode()).hexdigest()[:12],
                 'question': args.question, 'gold_evaluation_only': args.gold}]
    else:
        rows = source_rows(args.input, args.questions, args.phase)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(args.threads)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA requested but unavailable')
    print(f'Loading FROZEN {args.model} on {device}; {len(rows)} questions', flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.float16 if device == 'cuda' else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    model.requires_grad_(False)

    config = {'model': args.model, 'rows': rows, 'samples': args.samples,
              'checks': args.checks, 'adaptive_checks': args.adaptive_checks,
              'min_root_support': args.min_root_support, 'max_new_tokens': args.max_new_tokens,
              'max_check_tokens': args.max_check_tokens, 'seed': args.seed,
              'script_version': 1}
    hashkey = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    path = Path(args.output)
    data = {'key': hashkey, 'config': config, 'items': []}
    if path.exists():
        prior = json.loads(path.read_text(encoding='utf-8'))
        if prior.get('key') != hashkey:
            raise SystemExit(f'{path} has different parameters; use --output NEW_NAME.json')
        data = prior
        print(f'Resuming {len(data["items"])} completed questions.', flush=True)
    done = {r['id'] for r in data['items']}
    for i, row in enumerate(rows, 1):
        if row['id'] in done:
            continue
        result = evaluate_problem(row, model, tok, device, args, i)
        data['items'].append(result)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
        print_result(result, i, len(rows), args.show_text)
    print_summary(data['items'])
    print('Saved:', path.resolve(), flush=True)


if __name__ == '__main__':
    main()
