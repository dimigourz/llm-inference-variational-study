#!/usr/bin/env python3
"""Compare greedy, self-consistency, and arithmetic-weighted decoding on GSM8K.

CPU only. No accelerate, no datasets, no CUDA packages, no model training.
Uses one frozen Qwen3 model and the same generated responses for all three methods.

Install in a fresh virtual environment:
  python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
  python -m pip install 'transformers>=4.52.4' safetensors

Quick test without loading a model:
  python qwen_gsm8k_cpu_no_accelerate.py --self-test

Small experiment:
  python qwen_gsm8k_cpu_no_accelerate.py --questions 5 --samples 3 --max-new-tokens 256
"""

import argparse
import collections
import json
import math
import os
from pathlib import Path
import random
import re
import time
import urllib.request

GSM8K_URL = (
    'https://raw.githubusercontent.com/openai/grade-school-math/'
    'master/grade_school_math/data/test.jsonl'
)

# Accept numbers with commas and optional decimals, including negative values.
NUMBER = r'-?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)'
EQUATION_RE = re.compile(
    rf'(?<![\w.])(?P<a>{NUMBER})\s*(?P<op>[+\-*/×÷])\s*'
    rf'(?P<b>{NUMBER})\s*=\s*(?P<c>{NUMBER})(?![\w.])'
)
FINAL_RE = re.compile(rf'####\s*\$?\s*(?P<n>{NUMBER})')
BOX_RE = re.compile(rf'\\boxed\{{\s*\$?\s*(?P<n>{NUMBER})\s*\}}')
ANSWER_RE = re.compile(rf'(?:final\s+answer|answer\s+is)\s*[:=]?\s*\$?\s*(?P<n>{NUMBER})', re.I)
ALL_NUMBERS_RE = re.compile(NUMBER)


def parse_number(value):
    try:
        return float(value.replace(',', '').replace('$', '').strip())
    except (TypeError, ValueError):
        return None


def extract_answer(text):
    """Extract a numerical final answer; None if no number can be identified."""
    visible = text.rsplit('</think>', 1)[-1]
    for pattern in (FINAL_RE, BOX_RE, ANSWER_RE):
        matches = list(pattern.finditer(visible))
        if matches:
            return parse_number(matches[-1].group('n'))
    numbers = ALL_NUMBERS_RE.findall(visible)
    return parse_number(numbers[-1]) if numbers else None


def canonical_answer(value):
    """Use a stable key for vote tallying while retaining decimal answers."""
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), 6)


def arithmetic_checks(text):
    """Verify only simple literal a OP b = c claims; not full proof verification."""
    checked = failed = 0
    for match in EQUATION_RE.finditer(text):
        a, b, claimed = (parse_number(match.group(name)) for name in ('a', 'b', 'c'))
        if a is None or b is None or claimed is None:
            continue
        op = match.group('op')
        if op == '+':
            actual = a + b
        elif op == '-':
            actual = a - b
        elif op in ('*', '×'):
            actual = a * b
        elif op in ('/', '÷'):
            if abs(b) < 1e-15:
                continue
            actual = a / b
        else:
            continue
        checked += 1
        if not math.isclose(actual, claimed, rel_tol=1e-4, abs_tol=1e-4):
            failed += 1
    return checked, failed


def choose_answer(candidates, weights=None):
    """Vote by answer; break ties by earliest generated candidate."""
    if weights is None:
        weights = [1.0] * len(candidates)
    vote = {}
    for candidate, weight in zip(candidates, weights):
        answer = canonical_answer(candidate['answer'])
        if answer is not None:
            vote[answer] = vote.get(answer, 0.0) + float(weight)
    if not vote:
        return None
    # Dictionary preserves insertion order; max returns first on ties.
    return max(vote, key=vote.get)


def download_gsm8k(cache_path):
    cache_path = Path(cache_path).expanduser()
    if not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        print(f'Downloading GSM8K test data to {cache_path} ...', flush=True)
        try:
            urllib.request.urlretrieve(GSM8K_URL, cache_path)
        except Exception:
            cache_path.unlink(missing_ok=True)
            raise
    records = []
    with cache_path.open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    if not records:
        raise RuntimeError('GSM8K dataset is empty.')
    return records


def make_prompt(tokenizer, question, thinking):
    messages = [
        {'role': 'system', 'content': (
            'Solve the math problem carefully. Show short arithmetic steps when useful. '
            'Always finish your response with a separate line formatted exactly: #### <number>. '
            'Do not include any text after that line.'
        )},
        {'role': 'user', 'content': question},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=thinking,
        )
    except TypeError as exc:
        raise RuntimeError('Qwen3 needs a recent transformers version (>=4.52.4).') from exc


def generate_response(model, tokenizer, torch, prompt, sampled, max_new_tokens):
    tokens = tokenizer(prompt, return_tensors='pt')  # Stays on CPU.
    options = dict(
        max_new_tokens=max_new_tokens,
        do_sample=sampled,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        use_cache=True,
    )
    if sampled:
        options.update(temperature=0.7, top_p=0.9, top_k=20)
    with torch.inference_mode():
        output = model.generate(**tokens, **options)
    generated = output[0][tokens['input_ids'].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True), int(len(generated))


def correct(prediction, target):
    if prediction is None or target is None:
        return False
    return math.isclose(prediction, target, abs_tol=1e-4, rel_tol=1e-4)


def self_test():
    assert extract_answer('Reasoning...\n#### 1,234.5') == 1234.5
    assert extract_answer('Final answer: -12') == -12
    assert extract_answer('\\boxed{42}') == 42
    assert arithmetic_checks('2 + 3 = 5 and 8/2=5') == (2, 1)
    candidates = [{'answer': 2.0}, {'answer': 3.0}, {'answer': 3.0}]
    assert choose_answer(candidates) == 3.0
    assert choose_answer(candidates, [4, 1, 1]) == 2.0
    print('Self-test passed. No model, datasets, or accelerate needed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='Qwen/Qwen3-0.6B')
    parser.add_argument('--questions', type=int, default=30)
    parser.add_argument('--samples', type=int, default=4,
                        help='Responses per question, including first greedy response.')
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--thinking', action='store_true',
                        help='Enable Qwen3 thinking; CPU inference will be much slower.')
    parser.add_argument('--lambda-arithmetic', type=float, default=2.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--data-file', default='gsm8k_test.jsonl')
    parser.add_argument('--output', default='qwen_gsm8k_predictions.jsonl')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.questions < 1 or args.samples < 1:
        parser.error('--questions and --samples must be >= 1')
    if args.max_new_tokens < 1:
        parser.error('--max-new-tokens must be >= 1')

    # Make accidental GPU use impossible, even if another torch install is present.
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            'Missing dependency. Install CPU PyTorch and Transformers:\n'
            '  python -m pip install torch --index-url https://download.pytorch.org/whl/cpu\n'
            '  python -m pip install "transformers>=4.52.4" safetensors\n'
            f'Details: {exc}'
        ) from exc

    torch.set_num_threads(max(1, args.threads))
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    data = download_gsm8k(args.data_file)
    rng = random.Random(args.seed)
    chosen = rng.sample(data, k=min(args.questions, len(data)))

    print(f'Loading {args.model} on CPU (no CUDA, no accelerate)...', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32,
    ).to('cpu')
    model.eval()
    print('Model loaded. No fine-tuning; frozen inference only.', flush=True)

    summary = collections.Counter()
    total_generated_tokens = 0
    start = time.perf_counter()
    output_file = Path(args.output).expanduser()
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open('w', encoding='utf-8') as out:
        for index, record in enumerate(chosen, 1):
            target = extract_answer(record['answer'])
            prompt = make_prompt(tokenizer, record['question'], args.thinking)
            candidates = []
            for sample_no in range(args.samples):
                torch.manual_seed(args.seed + index * 1009 + sample_no)
                response, generated_tokens = generate_response(
                    model, tokenizer, torch, prompt,
                    sampled=(sample_no > 0),
                    max_new_tokens=args.max_new_tokens,
                )
                checked, failed = arithmetic_checks(response)
                # Heuristic: failures cost 1 each; no verifiable steps cost 0.25.
                energy = failed if checked else 0.25
                weight = math.exp(-args.lambda_arithmetic * energy)
                candidates.append({
                    'text': response,
                    'answer': extract_answer(response),
                    'checked': checked,
                    'failed': failed,
                    'energy': energy,
                    'weight': weight,
                    'generated_tokens': generated_tokens,
                })
                total_generated_tokens += generated_tokens

            greedy = canonical_answer(candidates[0]['answer'])
            majority = choose_answer(candidates)
            weighted = choose_answer(candidates, [c['weight'] for c in candidates])
            answers = {'greedy': greedy, 'majority': majority, 'arithmetic': weighted}
            for name, answer in answers.items():
                summary[name] += int(correct(answer, target))
            summary['questions'] += 1
            summary['arithmetic_changes'] += int(weighted != majority)
            summary['unverifiable_candidates'] += sum(c['checked'] == 0 for c in candidates)
            out.write(json.dumps({
                'question': record['question'], 'target': target,
                'predictions': answers, 'candidates': candidates,
            }, ensure_ascii=False) + '\n')
            out.flush()
            print(f'[{index:>3}/{len(chosen)}] gold={target} '
                  f'greedy={greedy} majority={majority} arithmetic={weighted} '
                  f'| time={time.perf_counter() - start:.0f}s', flush=True)

    count = summary['questions']
    print('\n=== GSM8K RESULTS (frozen model, CPU) ===')
    print(f'Model: {args.model}; questions: {count}; samples: {args.samples}; '
          f'thinking: {args.thinking}')
    for name in ('greedy', 'majority', 'arithmetic'):
        print(f'{name:>12}: {summary[name]}/{count} = {summary[name] / count:.1%}')
    print(f'Arithmetic selection changed majority decision on '
          f'{summary["arithmetic_changes"]}/{count} questions')
    print(f'Candidates without checkable arithmetic: '
          f'{summary["unverifiable_candidates"]}/{count * args.samples}')
    print(f'Generated tokens: {total_generated_tokens:,}')
    print(f'Elapsed: {time.perf_counter() - start:.1f}s')
    print(f'Predictions and responses: {output_file.resolve()}')
    print('\nWarning: arithmetic consistency checks only literal binary equations; '
          'they cannot verify an entire mathematical proof.')


if __name__ == '__main__':
    main()
