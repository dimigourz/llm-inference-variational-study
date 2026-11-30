#!/usr/bin/env python3
"""Inspect one-step corrections from the frozen-Qwen DFT experiment.

This is a DIAGNOSTIC, not a benchmark. It compares every method at the
SAME prefix and the SAME top-k candidate next tokens. No method generates
its own trajectory during the comparison.

Requires qwen_dft_inference_experiments.py in the same directory, plus
numpy scipy torch transformers datasets.

Example:
 python qwen_energy_probe.py --model Qwen/Qwen2.5-0.5B \
    --calibration 40 --features 6 --test-index 2 --top-k 5 \
    --max-new-tokens 150 --probe-count 4 --strength 1.0
"""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np

import qwen_dft_inference_experiments as exp


METHODS = (
    'base', 'pairwise', 'noisy_pair', 'mf1_pair', 'mf4_pair',
    'grad1_pair', 'grad4_pair', 'mf1_k', 'mf1_weighted',
)


def produce_baseline(model, tokenizer, prompt, device, max_new_tokens):
    """Record a deterministic baseline trace; candidates are probed later."""
    import torch
    ids = tokenizer(prompt, return_tensors='pt',
                    add_special_tokens=False).input_ids.to(device)
    original_len = ids.shape[1]
    start_ids = ids.clone()
    generated_ids = []
    margins = []
    with torch.inference_mode():
        for step in range(max_new_tokens):
            result = model(ids, use_cache=False, return_dict=True)
            logits = result.logits[0, -1].float()
            vals = torch.topk(logits, k=2).values
            margin = float((vals[0] - vals[1]).item())
            next_token = int(torch.argmax(logits).item())
            generated_ids.append(next_token)
            margins.append(margin)
            ids = torch.cat((ids, torch.tensor([[next_token]], device=device)), dim=1)
            generated = tokenizer.decode(ids[0, original_len:], skip_special_tokens=True)
            if next_token == tokenizer.eos_token_id:
                break
            if exp.parse_answer(generated) is not None and generated.endswith('\n'):
                break
            if '\nQuestion:' in generated:
                break
    return start_ids, generated_ids, margins, generated


def choose_steps(margins, count, manual):
    if manual:
        steps = sorted(set(int(s) for s in manual.split(',')))
        bad = [s for s in steps if not 0 <= s < len(margins)]
        if bad:
            raise ValueError(f'Out-of-range --steps {bad}; baseline had {len(margins)} tokens')
        return steps
    # Always include first step; remaining steps are the smallest-logit-margin
    # positions along the SAME baseline trajectory. This is diagnostic targeting,
    # not a statistical accuracy estimate.
    indexes = sorted(range(1, len(margins)), key=lambda i: (margins[i], i))
    return sorted([0] + indexes[:max(0, min(count-1, len(indexes)))])


def format_token(tok):
    return repr(tok).replace('\\n', '\\n')[:20]


def inspect_step(model, tok, prefix, step, top_k, mapper,
                 energy_models, free_energy_models, strength, device):
    import torch
    with torch.inference_mode():
        logits = model(prefix, use_cache=False, return_dict=True).logits[0, -1].float()
        vals, ids = torch.topk(logits, k=top_k)
        batch = torch.cat((prefix.expand(top_k, -1), ids[:, None]), dim=1)
        probe = model(batch, output_hidden_states=True,
                      use_cache=False, return_dict=True)
        states = mapper(probe.hidden_states[-1][:, -1].float().cpu().numpy())
    baseline_logits = vals.float().cpu().numpy()
    tokens = [tok.decode([int(t)]) for t in ids]
    baseline_best = int(ids[0])
    report = {
        'step': int(step), 'candidate_tokens': tokens,
        'baseline_logits': baseline_logits.tolist(),
        'binary_hidden_states': states.astype(int).tolist(),
        'methods': {},
    }

    for method in METHODS:
        if method == 'base':
            score = np.zeros(top_k, dtype=float)
        else:
            key, kind, num_steps = exp.get_mode_config(method)
            score = (energy_models[key].score(states) if kind == 'raw'
                     else free_energy_models[key].score(states, kind, num_steps))
            score = np.clip(score, -3, 3)  # Exactly as in the original decoder
        adjusted = baseline_logits + strength * score
        selected = int(np.argmax(adjusted))
        report['methods'][method] = {
            'raw_correction': np.round(score, 8).tolist(),
            'centered_correction': np.round(score - score[0], 8).tolist(),
            'adjusted_logits': np.round(adjusted, 8).tolist(),
            'score_range': float(np.ptp(score)),
            'chosen_index': selected,
            'chosen_token': tokens[selected],
            'changed_token': int(ids[selected]) != baseline_best,
            'logit_margin_vs_top2': float(adjusted[selected] -
                                           np.partition(adjusted, -2)[-2]),
        }
    # Pairwise versus relaxed scores: differences in *relative* corrections
    # matter for token choice; a constant offset does not.
    raw_pair = np.asarray(report['methods']['pairwise']['centered_correction'])
    for name in METHODS:
        scores = np.asarray(report['methods'][name]['centered_correction'])
        report['methods'][name]['relative_difference_from_pairwise'] = float(
            np.max(np.abs(scores - raw_pair)))

    # State and free-energy diagnostic: compare the BASE latent initialization
    # with one/four steps, for the top TWO candidate tokens, and both classes.
    fe = free_energy_models['pair']
    relax_log = []
    for candidate_idx in range(min(2, top_k)):
        obs = states[candidate_idx].astype(float)
        eta = fe.eta_scale * (2 * obs - 1)
        q0 = np.where(obs > 0.5, 1 - fe.noise, fe.noise)
        item = {'candidate': tokens[candidate_idx], 'binary_state': obs.tolist(),
                'initial_q': q0.tolist(), 'class_statistics': {}}
        for cls, logp in [('good', fe.loggood), ('bad', fe.logbad)]:
            F0 = -float(fe._elbo(q0, eta, logp))
            by_method = {}
            for name, kind, steps in [('mf1','mf',1), ('mf4','mf',4),
                                      ('grad1','grad',1), ('grad4','grad',4)]:
                elbo, q = fe._relax(obs, logp, kind, steps)
                by_method[name] = {
                    'final_F': -float(elbo),
                    'F_change': -float(elbo) - F0,
                    'max_abs_q_shift': float(np.max(np.abs(q - q0))),
                    'q': np.round(q, 6).tolist(),
                }
            item['class_statistics'][cls] = {'initial_F': F0,
                                             'relaxations': by_method}
        relax_log.append(item)
    report['relaxation_diagnostics'] = relax_log
    return report


def print_report(info, strength):
    print(f"\n{'='*90}")
    print(f"STEP {info['step']}: common prefix, same candidates; strength={strength:g}")
    print('  Candidate tokens and baseline logits:')
    for j, (t, z, st) in enumerate(zip(info['candidate_tokens'],
                                       info['baseline_logits'],
                                       info['binary_hidden_states'])):
        print(f'    [{j}] {format_token(t):20s} logit={z:9.4f}  bits={st}')
    print('  Corrections are relative to candidate [0]; constants cancel in argmax.')
    print(f"  {'Method':18s} {'range':>9s} {'max|d-vs-pair|':>15s} {'choice':>18s} {'changed?':>9s}  center offsets")
    for name, v in info['methods'].items():
        offsets = ', '.join(f'{z:+.3f}' for z in v['centered_correction'])
        print(f"  {name:18s} {v['score_range']:9.4f} "
              f"{v['relative_difference_from_pairwise']:15.4f} "
              f"{format_token(v['chosen_token']):>18s} "
              f"{str(v['changed_token']):>9s}  [{offsets}]")
    print('  Free-energy tests, relative to initial q (negative means F decreased):')
    for x in info['relaxation_diagnostics']:
        print(f"    Token {format_token(x['candidate'])}, initial q={np.round(x['initial_q'], 3).tolist()}")
        for label, value in x['class_statistics'].items():
            changes = '; '.join(f'{m}: dF={a["F_change"]:+.5f}, max|dq|={a["max_abs_q_shift"]:.4f}'
                                for m,a in value['relaxations'].items())
            print(f"      {label:4s} initial F={value['initial_F']:+.5f}  {changes}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--model', default='Qwen/Qwen2.5-0.5B')
    ap.add_argument('--calibration', type=int, default=40)
    ap.add_argument('--features', type=int, default=6)
    ap.add_argument('--top-k', type=int, default=5)
    ap.add_argument('--test-index', type=int, default=2,
                    help='1-based index from shuffled GSM8K test set (same seed as original)')
    ap.add_argument('--max-new-tokens', type=int, default=150)
    ap.add_argument('--probe-count', type=int, default=4,
                    help='probe first step + lowest-margin baseline steps')
    ap.add_argument('--steps', default='',
                    help='optional comma-separated 0-based decoding steps; overrides --probe-count')
    ap.add_argument('--strength', type=float, default=1.0)
    ap.add_argument('--regularization', type=float, default=0.05)
    ap.add_argument('--noise', type=float, default=0.12)
    ap.add_argument('--damping', type=float, default=0.65)
    ap.add_argument('--gradient-step', type=float, default=0.5)
    ap.add_argument('--fewshot', type=int, default=2)
    ap.add_argument('--seed', type=int, default=123)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    ap.add_argument('--output', default='qwen_energy_probe_results.json')
    args = ap.parse_args()
    if args.calibration < 20 or args.features < 5 or args.features > 10:
        ap.error('calibration>=20 and 5<=features<=10 required')
    if not 2<=args.top_k<=30 or args.strength<0 or args.max_new_tokens<16:
        ap.error('2<=top-k<=30, strength>=0, max-new-tokens>=16 required')
    if args.test_index<1 or args.probe_count<1:
        ap.error('test-index>=1 and probe-count>=1 required')
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    print('Loading GSM8K and fitting the SAME energies as the original script ...', flush=True)
    ds = load_dataset('openai/gsm8k', 'main')
    train, test = list(ds['train']), list(ds['test'])
    rng.shuffle(train)
    rng.shuffle(test)
    if args.test_index>len(test):
        ap.error('test-index exceeds available test examples')
    examples = train[:args.fewshot]
    calibration = train[args.fewshot:args.fewshot+args.calibration]
    item = test[args.test_index-1]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device).eval()
    model.requires_grad_(False)
    print(f'Qwen frozen on {device}; collecting calibration states ...', flush=True)
    paired = exp.collect_hidden_groups(model,tokenizer,calibration,examples,rng,device)
    split = len(paired)//2
    pos1 = np.concatenate([p[0] for p in paired[:split]])
    neg1 = np.concatenate([p[1] for p in paired[:split]])
    pos2 = np.concatenate([p[0] for p in paired[split:]])
    neg2 = np.concatenate([p[1] for p in paired[split:]])
    mapper = exp.Binarizer(args.features).fit(pos1,neg1)
    p1,n1 = mapper(pos1),mapper(neg1)
    p2,n2 = mapper(pos2),mapper(neg2)
    directions = exp.learn_directions(p1,n1,min(2,args.features))
    families = {
        'pair': exp.FeatureFamily(args.features,'pairwise'),
        'k': exp.FeatureFamily(args.features,'kpairwise'),
        'weighted': exp.FeatureFamily(args.features,'weightedmulti',directions),
    }
    energies, free_energies = {}, {}
    for key, family in families.items():
        e = exp.LikelihoodEnergy(family,args.regularization).fit(p2,n2)
        energies[key] = e
        free_energies[key] = exp.FreeEnergyScorer(
            e, args.noise,args.damping,args.gradient_step)
    energies['pairwise'] = energies['pair']  # Match original decode() mode mapping
    print(f'Selected hidden dimensions: {mapper.dims.tolist()}', flush=True)
    print(f'Test question [{args.test_index}]: {item["question"]}', flush=True)
    print(f'GOLD: {exp.gold_answer(item["answer"]):g}', flush=True)
    prompt = exp.make_prompt(item['question'],examples)
    prefix, generated_ids, margins, baseline_text = produce_baseline(
        model, tokenizer,prompt,device,args.max_new_tokens)
    print(f'Baseline generated {len(generated_ids)} tokens; parsed answer '
          f'{exp.parse_answer(baseline_text)}; text:\n{baseline_text}', flush=True)
    positions = choose_steps(margins,args.probe_count,args.steps)
    print('Probe positions:', positions, '(first + low-logit-margin positions)',flush=True)
    probes = []
    for step in positions:
        history = (torch.tensor([generated_ids[:step]],dtype=prefix.dtype,device=device)
                   if step else None)
        current_prefix = torch.cat((prefix,history),dim=1) if history is not None else prefix
        info = inspect_step(model,tokenizer,current_prefix,step,args.top_k,mapper,
                            energies,free_energies,args.strength,device)
        probes.append(info)
        print_report(info,args.strength)
    payload = {
        'settings':vars(args), 'weights_frozen':True,
        'question':item['question'], 'gold':exp.gold_answer(item['answer']),
        'baseline_text':baseline_text,'baseline_answer':exp.parse_answer(baseline_text),
        'hidden_dimensions':mapper.dims.tolist(),'probes':probes,
        'interpretation':('This compares token corrections at identical baseline prefixes. '
            'Changes in energy scores need not change the best token. '
            'Lower variational free energy is not equivalent to better reasoning.'),
    }
    Path(args.output).write_text(json.dumps(payload,indent=2),encoding='utf-8')
    print(f'\nSaved diagnostics to {args.output}', flush=True)


if __name__ == '__main__':
    main()
