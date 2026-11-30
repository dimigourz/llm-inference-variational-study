#!/usr/bin/env python3
"""Frozen Qwen: SAMPLE-GUIDED DIRECTION + NONLOCAL complete-path inference.

Scientific objective
--------------------
Test whether independent complete-answer samples supply a useful *direction*
for selecting reasoning trajectories from a DISJOINT candidate pool. The
same procedure is used for math, logic, grounded factual, planning, code,
science, and any A/B/C/D problem. It is *not* an established truth verifier.

Two separately seeded pools:
  GUIDE: independently sampled complete answers -> empirical p_sample(A..D).
         GUIDE samples NEVER enter the optimized candidate pool.
  CANDIDATES: branching search trajectories plus optional independent
         HOLDOUT completions. Only these can be chosen by graph optimization.

Let p0 = Qwen's option distribution before reasoning; p_sample = smoothed
empirical GUIDE distribution, and d = p_sample - p0. For each candidate i,
let delta_i = p_i - p0, where p_i is Qwen's option distribution after
reading that candidate's reasoning, with explicit final answer lines stripped.
The *sampled direction* D_i is cosine(delta_i,d), not Qwen's confidence gain
in its own answer. It can still be wrong if GUIDE samples share an error.

Minimize F(q) = -(a + ell + gamma*D)^T q + T sum q log q
                - (kappa/2) q^T J q + (tau/2) q^T K_spectral q
on the simplex, where a=answer logp, ell=trajectory mean logp,
J_ij=cosine(delta_i,delta_j) for different first branches, and K_spectral
is graph Fourier regularization. The objective selects among candidates,
not new answers. A low energy does NOT certify a correct answer.

Controls (same CANDIDATE trajectories): answer-only, answer+nonlocal,
answer+sampled-direction, full, spectral, shuffled edges, reversed/shuffled
sampled direction, candidate-only vote, model-likelihood; additional-sampling
majority vote uses GUIDE samples (with no candidate search). Also print
reachable-correct-answer oracle (POST-HOC ONLY), compute cost, and full logs.

Needs in the SAME directory:
  qwen_complete_trajectory_search_scoring_fixed.py
Requires torch, transformers, numpy. Model weights are frozen.

Quick start:
  python qwen_sampled_direction_nonlocal.py --self-test
  python qwen_sampled_direction_nonlocal.py --model Qwen/Qwen2.5-1.5B \\
      --questions 2 --guide-samples 6 --branches 3 --completions 2 \\
      --candidate-samples 2 --show-paths --output qwen_sample_direction_2.json
  python qwen_sampled_direction_nonlocal.py --questions 6 --guide-samples 8 \\
      --candidate-samples 3 --output qwen_sample_direction_6.json

No checkpoint execution is claimed. Numerical/parser self-tests only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import re
import time
from pathlib import Path

import numpy as np

import qwen_complete_trajectory_search_scoring_fixed as core

LABELS = 'ABCD'

# The previous parser missed valid labels such as "So the answer is - C."
# and "So the answer is (D)." Those errors erased sampled evidence.
# Match a contextual answer declaration, not arbitrary occurrences of A-D.
_EXPLICIT_ANSWER_RE = re.compile(
    r'\b(?:the\s+)?(?:(?:correct|final)\s+)?answer\s*(?::|is)\s*'
    r'(?:[-–—]\s*)?(?:option\s*)?[\(\[]?\s*([A-D])\s*[\)\]]?'
    r'(?=\W|$)', re.IGNORECASE)
_CORRECT_OPTION_RE = re.compile(
    r'\b(?:the\s+)?correct\s+option\s+is\s*(?:[-–—]\s*)?'
    r'[\(\[]?\s*([A-D])\s*[\)\]]?(?=\W|$)', re.IGNORECASE)
_FINAL_LINE_RE = re.compile(
    r'(?im)^\s*(?:[\(\[]\s*)?([A-D])\s*[\)\]]?\s*[).:]?\s*$', re.IGNORECASE)
_FINAL_NUMERIC_OPTION_RE = re.compile(
    r'(?im)^\s*([A-D])\s*[).:]\s*\$?\s*[-+]?\d[\d,.]*\s*$', re.IGNORECASE)


def extracted_choice_robust(text):
    """Only an explicitly written option is evidence of an independent draw.

    No gold answer is consulted. Require a contextual answer declaration or an
    unambiguous final option line. Prefer the last explicit declaration.
    """
    t = core.clean_generation(text)
    hits = []
    for pattern in (_EXPLICIT_ANSWER_RE, _CORRECT_OPTION_RE,
                    _FINAL_LINE_RE, _FINAL_NUMERIC_OPTION_RE):
        for m in pattern.finditer(t):
            hits.append((m.start(), m.group(1).upper()))
    if hits:
        return max(hits, key=lambda p: p[0])[1]
    return core.extracted_choice(t)


def strip_answer_robust(text):
    """Exclude contextual option declarations from posterior scoring."""
    t = core.strip_answer_for_confidence(text)
    t = _EXPLICIT_ANSWER_RE.sub('', t)
    t = _CORRECT_OPTION_RE.sub('', t)
    # Remove option-only trailing lines (without treating prose bullets as labels).
    t = _FINAL_LINE_RE.sub('', t)
    return t.strip()


def normalize(v):
    a = np.asarray(v, dtype=float)
    s = float(a.sum())
    if not math.isfinite(s) or s <= 0:
        raise ValueError('Probability vector must have finite positive sum')
    return a / s


def cos(v, w, eps=1.e-10):
    a = np.asarray(v, dtype=float)
    b = np.asarray(w, dtype=float)
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 0.0 if den < eps else float(np.clip(np.dot(a, b) / den, -1., 1.))


def count_samples(guide):
    # Count ONLY answers that the model explicitly generated. A scored-logit
    # fallback is NOT independent sampled evidence and would bias direction.
    counts = np.zeros(4, dtype=float)
    for entry in guide:
        if entry['source'] == 'explicit' and isinstance(entry.get('prediction'), str) and entry['prediction'] in LABELS:
            counts[LABELS.index(entry['prediction'])] += 1
    return counts


def estimated_direction(p0, guide, prior_strength=2.):
    """Dirichlet-style shrinkage of sampled frequencies toward model prior.

    This is a heuristic, NOT calibrated Bayes: p0 comes from bare option-label
    logits, and samples come from full reasoning generation.
    """
    p0 = normalize(p0)
    counts = count_samples(guide)
    n = float(counts.sum())
    if n <= 0:
        return p0.copy(), np.zeros_like(p0), counts
    p_sample = normalize((counts + prior_strength * p0) / (n + prior_strength))
    return p_sample, p_sample - p0, counts


def independent_samples(lm, item, args, kind, count):
    """Generate from the ORIGINAL prompt, independent of candidate branches.

    Unlike core.extra_sampling, here no sample from GUIDE is fed to the tree,
    and non-explicit option predictions are NOT included in p_sample.
    """
    p = core.base_prompt(item)
    records = []
    for i in range(count):
        raw = lm.generate(
            p,
            core.stable_seed(args.seed, item['id'], kind, i),
            args.completion_tokens, greedy=False, stop_on_line=False,
        )
        text = core.trim_after_answer(raw)
        answer = extracted_choice_robust(text)
        if isinstance(answer, str) and answer in LABELS:
            source = 'explicit'
        else:
            # This is useful as a candidate fallback, NOT counted as sampled
            # evidence. Keep the distinction visible in every output.
            source = 'logit_fallback'
            stripped = strip_answer_robust(text)
            probs = lm.choice_probs(p + stripped + '\nFinal answer: ')
            answer = max(LABELS, key=lambda a: probs[a])
        records.append(dict(prediction=answer, source=source, text=text))
    return records


def independent_candidate_path(lm, item, record, idx):
    """Convert HOLDOUT sample to a candidate, disjoint from GUIDE samples."""
    p = core.base_prompt(item)
    body = record['text']
    a = record['prediction']
    stripped = strip_answer_robust(body)
    probs = lm.choice_probs(p + stripped + '\nFinal answer: ')
    return dict(branch=1000 + idx, completion_index=1, first_step=core.first_line(body),
                continuation=body, trajectory=body, prediction=a,
                answer_source=record['source'], answer_probs=probs,
                answer_confidence=float(probs[a]), path_mean_logp=lm.logprob(p, body),
                origin='holdout')


def candidate_pool(lm, item, args):
    first, paths = core.branch_pool(lm, item, args)
    for p in paths:
        p['origin'] = 'branch'
        robust = extracted_choice_robust(p['trajectory'])
        if robust is not None:
            p['prediction'] = robust
            p['answer_source'] = 'explicit'
        # Always recalculate answer probabilities with the robustly stripped
        # text, to reduce answer-copying effects on the answer score.
        stripped = strip_answer_robust(p['trajectory'])
        probs = lm.choice_probs(core.base_prompt(item) + stripped + '\nFinal answer: ')
        p['answer_probs'] = probs
        p['answer_confidence'] = float(probs[p['prediction']])
    extra = independent_samples(lm, item, args, 'candidate_holdout', args.candidate_samples)
    seen = {(p['trajectory'].strip().casefold(), p['prediction']) for p in paths}
    for ix, row in enumerate(extra):
        p = independent_candidate_path(lm, item, row, ix)
        key = (p['trajectory'].strip().casefold(), p['prediction'])
        if key not in seen:
            seen.add(key)
            paths.append(p)
    return first, paths, extra


def posterior_features(lm, item, paths, p0, direction):
    """Model option distributions at two points for every candidate path.

    We always compare vectors on the SAME ordered A/B/C/D option space.
    The explicit answer lines are stripped, but any implicit answer in the
    reasoning is still visible; this signal is NOT a truth probability.
    """
    prompt = core.base_prompt(item)
    features = []
    for path in paths:
        mid = strip_answer_robust(path['first_step'])
        full = strip_answer_robust(path['trajectory'])
        p1d = lm.choice_probs(prompt + mid + '\nFinal answer: ')
        p2d = lm.choice_probs(prompt + full + '\nFinal answer: ')
        p1 = normalize([p1d[k] for k in LABELS])
        p2 = normalize([p2d[k] for k in LABELS])
        delta = p2 - p0
        idx = LABELS.index(path['prediction'])
        features.append(dict(prior_distribution=p0.tolist(),
                             intermediate_distribution=p1.tolist(),
                             final_distribution=p2.tolist(),
                             delta_distribution=delta.tolist(),
                             answer_raw=float(np.log(max(p2[idx], 1.e-9))),
                             sampled_direction_raw=cos(delta, direction),
                             sampled_direction_dot=float(np.dot(delta, direction)),
                             sample_direction_norm=float(np.linalg.norm(direction)),
                             candidate_change_norm=float(np.linalg.norm(delta))))
    return features


def graph_interactions(paths, features):
    """Nonlocal, predictive interaction; not entailment or truth."""
    n = len(paths)
    j = np.zeros((n, n), dtype=float)
    shifts = [np.array(f['delta_distribution'], dtype=float) for f in features]
    for i in range(n):
        for k in range(i + 1, n):
            if paths[i]['branch'] == paths[k]['branch']:
                continue
            j[i, k] = j[k, i] = cos(shifts[i], shifts[k])
    return j


def policy_for(steps, b, j, args, tag, kappa=0., tau=0.):
    q, energy, eig = core.minimize_energy(
        b, j, args.temperature, kappa, tau,
        core.stable_seed(args.seed, 'sampledir', tag)
    )
    idx = int(np.argmax(q))
    return dict(index=idx, prediction=steps[idx]['prediction'],
                q=q.tolist(), energy=energy, graph_eigenvalues=eig)


def shuffled_edges(j, seed):
    j = np.asarray(j, dtype=float)
    n = len(j)
    upper = np.triu_indices(n, 1)
    x = j[upper].copy()
    np.random.default_rng(seed).shuffle(x)
    fake = np.zeros_like(j)
    fake[upper] = x
    fake[upper[1], upper[0]] = x
    return fake


def choose_vote(answers, fallback='A'):
    if not answers:
        return fallback
    c = Counter(x for x in answers if isinstance(x, str) and x in LABELS)
    if not c:
        return fallback
    top = max(c.values())
    winners = {k for k, v in c.items() if v == top}
    return fallback if fallback in winners else next((a for a in answers if a in winners), fallback)


def select_policies(paths, features, p0, p_sample, direction, counts, args, item_id=''):
    if not paths:
        return {}, {}
    n = len(paths)
    a = core.score_z([f['answer_raw'] for f in features])
    ll = core.score_z([p['path_mean_logp'] for p in paths])
    delta = [np.array(f['delta_distribution'], float) for f in features]
    raw_d = np.array([cos(di, direction) for di in delta], float)
    d = core.score_z(raw_d)
    j = graph_interactions(paths, features)
    base = args.answer_weight * a + args.likelihood_weight * ll
    b_d = base + args.direction_weight * d
    # Negative controls preserve direction magnitude, alter its sign or map
    # evidence to the wrong option labels.
    perm = np.random.default_rng(core.stable_seed(args.seed, item_id, 'shuffle_labels')).permutation(4)
    random_direction = direction[perm]
    d_fake = core.score_z([cos(di, random_direction) for di in delta])
    fake_j = shuffled_edges(j, core.stable_seed(args.seed, item_id, 'shuffle_j'))

    policies = {}
    score_variants = [
        ('answer_only', args.answer_weight * a, 0., 0., j),
        ('answer_likelihood', base, 0., 0., j),
        ('answer_nonlocal', base, args.kappa, 0., j),
        ('answer_sample_direction', b_d, 0., 0., j),
        ('full', b_d, args.kappa, 0., j),
        ('full_spectral', b_d, args.kappa, args.spectral_tau, j),
        ('shuffled_nonlocal', b_d, args.kappa, 0., fake_j),
        ('reversed_direction', base - args.direction_weight * d, args.kappa, 0., j),
        ('shuffled_direction', base + args.direction_weight * d_fake, args.kappa, 0., j),
    ]
    for name, b, k, tau, jm in score_variants:
        policies[name] = policy_for(paths, b, jm, args, f'{item_id}:{name}', kappa=k, tau=tau)

    lik_idx = int(np.argmax(ll))
    policies['likelihood'] = dict(index=lik_idx, prediction=paths[lik_idx]['prediction'])
    # A simpler baseline: choose among candidates using sampled answer support.
    # If the sampled modal answer isn't in the candidate pool, this can only
    # choose an existing candidate. It cannot hallucinate a missing path.
    sampled_candidate_weights = np.array([
        float(p_sample[LABELS.index(p['prediction'])]) for p in paths
    ])
    sample_idx = int(np.argmax(sampled_candidate_weights + 1.e-9 * ll))
    policies['sample_freq_candidate'] = dict(index=sample_idx,
        prediction=paths[sample_idx]['prediction'])
    vote_pred = choose_vote([p['prediction'] for p in paths], fallback=paths[lik_idx]['prediction'])
    policies['candidate_vote'] = dict(prediction=vote_pred)
    diagnostics = dict(answer_z=a.tolist(), likelihood_z=ll.tolist(),
        sampled_direction_raw=raw_d.tolist(), sampled_direction_z=d.tolist(),
        unary_full=b_d.tolist(), sampled_counts=counts.tolist(),
        prior_distribution=p0.tolist(), sample_distribution=p_sample.tolist(),
        sample_direction=direction.tolist(), nonlocal_j=j.tolist(),
        permuted_option_index=perm.tolist(), shuffled_direction_z=d_fake.tolist())
    return policies, diagnostics


def self_test():
    core.self_test()
    assert abs(cos([1., 0.], [1., 0.]) - 1.) < 1e-10
    assert abs(cos([1., 0.], [-1., 0.]) + 1.) < 1e-10
    assert cos([0., 0.], [1., 0.]) == 0.
    samples = [dict(source='explicit', prediction=x) for x in 'CCCA']
    samples.append(dict(source='logit_fallback', prediction='A'))
    prior = np.array([.4, .2, .3, .1])
    ps, direct, counts = estimated_direction(prior, samples, prior_strength=2.)
    assert np.allclose(counts, [1, 0, 3, 0])
    assert abs(ps.sum() - 1.) < 1.e-9
    assert direct[2] > 0 and direct[0] < 0
    assert estimated_direction(prior, [], 2.)[1].sum() == 0
    assert np.allclose(estimated_direction(prior, [], 2.)[1], np.zeros(4))
    assert choose_vote(list('AACC'), fallback='C') == 'C'
    assert choose_vote(list('AACC'), fallback='B') == 'A'
    assert choose_vote([None, 'C', None], fallback='A') == 'C'
    assert count_samples([{'source':'explicit','prediction':None},
                          {'source':'explicit','prediction':'B'}]).tolist() == [0.,1.,0.,0.]

    # Regression test: an actual generation that contains no explicit A/B/C/D
    # must fall back to next-token option probabilities without crashing.
    class MockLM:
        def generate(self, *args, **kwargs):
            return 'The calculation requires more information.'
        def choice_probs(self, prompt):
            return {'A': 0.1, 'B': 0.1, 'C': 0.7, 'D': 0.1}
    class SampleArgs:
        seed = 123
        completion_tokens = 32
    sample = independent_samples(MockLM(), core.BUILTIN[0], SampleArgs(), 'guide', 1)
    assert sample[0]['prediction'] == 'C'
    assert sample[0]['source'] == 'logit_fallback'
    assert count_samples(sample).sum() == 0
    # Real regressions from Brenda's printed GUIDE traces.
    assert extracted_choice_robust('So the answer is - C.') == 'C'
    assert extracted_choice_robust('So the answer is (D).') == 'D'
    assert extracted_choice_robust('The answer is B. This is because ...') == 'B'
    assert extracted_choice_robust('Final answer: C') == 'C'
    assert extracted_choice_robust('A) $525') == 'A'
    assert extracted_choice_robust('B) Ship the product') is None
    assert extracted_choice_robust('So the calculation is $975.') is None
    assert 'answer is' not in strip_answer_robust('So the answer is - C.').lower()
    class MockExplicitLM(MockLM):
        def generate(self, *args, **kwargs):
            return 'Total interest = 225 * 3 = 675\nTotal = 975\nSo the answer is - C.'
    explicit = independent_samples(MockExplicitLM(), core.BUILTIN[0], SampleArgs(), 'guide', 1)
    assert explicit[0]['source'] == 'explicit' and explicit[0]['prediction'] == 'C'
    assert count_samples(explicit).tolist() == [0., 0., 1., 0.]

    # Opposing candidate directions can be distinguished when a reliable
    # sampled direction exists; this does NOT test truth discrimination.
    paths = [dict(branch=1, prediction='A', path_mean_logp=-.5),
             dict(branch=2, prediction='C', path_mean_logp=-.5)]
    v = np.array([-.2, 0., .2, 0.])
    f = [dict(answer_raw=-.5, delta_distribution=(-v).tolist()),
         dict(answer_raw=-.5, delta_distribution=v.tolist())]
    class Args: pass
    args=Args()
    args.answer_weight=1.;args.likelihood_weight=.4;args.direction_weight=2.
    args.kappa=0.;args.spectral_tau=0.;args.temperature=.8;args.seed=20261122
    poli, diag = select_policies(paths, f, prior, ps, v, counts, args, item_id='test')
    assert poli['answer_sample_direction']['prediction'] == 'C'
    assert poli['answer_only']['q'][0] == poli['answer_only']['q'][1] or abs(
        poli['answer_only']['q'][0]-poli['answer_only']['q'][1]) < 1e-9
    assert poli['full']['prediction'] == 'C'
    for vrow in poli.values():
        if 'q' in vrow:
            assert abs(sum(vrow['q']) - 1.) < 1.e-8
            assert all(t >= -1.e-12 for t in vrow['q'])
    j = graph_interactions(paths, f)
    assert np.allclose(j, j.T) and j[0, 1] < 0
    assert np.allclose(np.diag(j), 0)
    assert 'answer' not in core.base_prompt(core.BUILTIN[0])
    q = dict(core.BUILTIN[0]);before=core.base_prompt(q);q['answer']='D'
    assert core.base_prompt(q)==before
    assert len(poli) == 12
    print('SELF-TEST PASSED: disjoint guide/candidates, explicit-only guide counts, '
          'sampled direction, robust explicit-answer parsing, J interactions, simplex energy, controls, gold isolation.')


def main():
    ap=argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--model', default='Qwen/Qwen2.5-1.5B')
    ap.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--input', default='')
    ap.add_argument('--domains', default='')
    ap.add_argument('--questions', type=int, default=2)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--branches', type=int, default=3)
    ap.add_argument('--completions', type=int, default=2)
    ap.add_argument('--guide-samples', type=int, default=6)
    ap.add_argument('--candidate-samples', type=int, default=2,
                    help='Additional independent candidate trajectories, DISJOINT from guide')
    ap.add_argument('--completion-tokens', type=int, default=144)
    ap.add_argument('--step-tokens', type=int, default=64)
    ap.add_argument('--prior-strength', type=float, default=2.)
    ap.add_argument('--answer-weight', type=float, default=1.)
    ap.add_argument('--likelihood-weight', type=float, default=.4)
    ap.add_argument('--direction-weight', type=float, default=.65)
    ap.add_argument('--kappa', type=float, default=.6)
    ap.add_argument('--spectral-tau', type=float, default=.5)
    ap.add_argument('--temperature', type=float, default=.8)
    ap.add_argument('--seed', type=int, default=20261122)
    ap.add_argument('--show-paths', action='store_true')
    ap.add_argument('--output', default='qwen_sampled_direction_results.json')
    args = ap.parse_args()
    if args.self_test:
        self_test();return
    if args.questions < 0 or args.guide_samples < 1 or args.branches < 2 or args.completions < 1 or args.candidate_samples < 0:
        ap.error('Require questions>=0, guide-samples>=1, branches>=2, completions>=1, candidate-samples>=0')
    if args.temperature <= 0 or args.prior_strength < 0:
        ap.error('Require temperature>0 and prior-strength>=0')

    rows=core.read_items(args)
    if not rows:
        raise SystemExit('No questions selected')
    if any('options' not in r for r in rows):
        raise SystemExit('This controlled experiment requires A/B/C/D choices; same procedure across all supported domains.')
    lm=core.QwenFrozen(args.model, args.device, args.threads)
    result=[];begin=time.monotonic()
    method_order=['baseline', 'guide_vote', 'candidate_vote', 'combined_vote',
        'likelihood', 'answer_only', 'answer_likelihood',
        'sample_freq_candidate', 'answer_nonlocal', 'answer_sample_direction',
        'full', 'full_spectral', 'shuffled_nonlocal',
        'reversed_direction', 'shuffled_direction']
    for i,item in enumerate(rows, 1):
        print(f'\n[{i}/{len(rows)}] {item["domain"]}: {item["question"][:124]}', flush=True)
        before=vars(lm.usage).copy()
        baseline=core.baselines(lm,item,args)
        raw_prior=lm.choice_probs(core.base_prompt(item)+'\nFinal answer: ')
        p0=normalize([raw_prior[a] for a in LABELS])
        guide=independent_samples(lm,item,args,'guide',args.guide_samples)
        p_sample, direction, guide_counts=estimated_direction(p0,guide,args.prior_strength)
        first,paths,holdout=candidate_pool(lm,item,args)
        selected={'baseline':dict(prediction=baseline['prediction'])}
        # Only the independently generated GUIDE pool is used to estimate d.
        # Guide_vote uses the same pool as a standalone self-consistency baseline.
        guide_explicit=[s['prediction'] for s in guide if s['source']=='explicit']
        selected['guide_vote']=dict(prediction=choose_vote(guide_explicit, baseline['prediction']),
                                    counts=dict(Counter(guide_explicit)))
        if paths:
            features=posterior_features(lm,item,paths,p0,direction)
            policies,diag=select_policies(paths,features,p0,p_sample,direction,guide_counts,args,item['id'])
            selected.update(policies)
            combined=guide_explicit+[p['prediction'] for p in paths]
            selected['combined_vote']=dict(prediction=choose_vote(combined,baseline['prediction']),
                                           counts=dict(Counter(combined)))
        else:
            features=[];diag={}
            selected['candidate_vote']=dict(prediction=baseline['prediction'])
            selected['combined_vote']=dict(prediction=selected['guide_vote']['prediction'])
        # GOLD is read only after all inference and policy selections.
        gold=item.get('answer')
        correctness={name:core.evaluate(gold,x['prediction']) for name,x in selected.items()}
        reachable=any(core.evaluate(gold,p['prediction']) for p in paths) if gold is not None else None
        # Main guide oracle measures ACTUALLY GENERATED labels, not fallback
        # guesses from a separate scoring call.
        guide_has=any(s['source']=='explicit' and core.evaluate(gold,s['prediction'])
                      for s in guide) if gold is not None else None
        guide_fallback_has=any(core.evaluate(gold,s['prediction']) for s in guide) if gold is not None else None
        print(f'  baseline={baseline["prediction"]} guide_counts={dict(zip(LABELS,guide_counts.astype(int).tolist()))} '
              f'guide_vote={selected["guide_vote"]["prediction"]} candidate_paths={len(paths)} '
              f'candidate_oracle={reachable} guide_oracle_explicit={guide_has} '
              f'guide_oracle_including_fallback={guide_fallback_has}',flush=True)
        print('  p0=',np.round(p0,3).tolist(),'p_sample=',np.round(p_sample,3).tolist(),
              'sample_direction=',np.round(direction,3).tolist(),flush=True)
        for name in method_order:
            if name not in selected:continue
            row=selected[name]
            decision='CORRECT' if correctness[name] is True else ('wrong' if correctness[name] is False else 'unscored')
            sx=f' q={max(row["q"]):.3f}' if 'q' in row else ''
            print(f'  {name:23s} {row["prediction"]:1s} {decision:8s}{sx}',flush=True)
        if args.show_paths:
            for ix,s in enumerate(guide):
                print(f'    GUIDE {ix+1}: {s["prediction"]} ({s["source"]}): '
                      +s['text'][:165].replace('\n',' / '),flush=True)
            for ix,(p,f) in enumerate(zip(paths,features)):
                print(f'    PATH {ix+1} {p["origin"]} from_branch={p["branch"]} '
                      f'ans={p["prediction"]} D_sample={f["sampled_direction_raw"]:+.3f} '
                      f'logp={p["path_mean_logp"]:+.3f} '
                      f'gold_POST_HOC={core.evaluate(gold,p["prediction"])}',flush=True)
                print('      '+p['trajectory'][:230].replace('\n',' / '),flush=True)
            print('    J=',np.round(diag.get('nonlocal_j',[]),2).tolist(),flush=True)
        after=vars(lm.usage).copy()
        usage={k:after[k]-before[k] for k in before}
        result.append(dict(id=item['id'],domain=item['domain'],question=item['question'],
            options=item.get('options'),gold=gold,baseline=baseline,guide=guide,
            guide_counts=guide_counts.astype(int).tolist(), guide_prior=p0.tolist(),
            guide_distribution=p_sample.tolist(), sampled_direction=direction.tolist(),
            first_steps=first, candidate_holdout=holdout, candidate_paths=paths,
            candidate_features=features, diagnostics=diag, selected=selected,
            correctness=correctness, candidate_oracle=reachable,
            guide_oracle=guide_has, guide_oracle_including_fallback=guide_fallback_has, usage=usage))
        Path(args.output).write_text(json.dumps(dict(config=vars(args),model=args.model,
            results=result, total_usage=vars(lm.usage), elapsed_s=time.monotonic()-begin),indent=2))
        print(f'  saved {args.output}',flush=True)

    print('\n========== SAMPLE-GUIDED NONLOCAL INFERENCE ==========',flush=True)
    evaluated=[r for r in result if r['gold'] is not None]
    if evaluated:
        n=len(evaluated)
        print(f'Candidate oracle: {sum(r["candidate_oracle"] for r in evaluated)}/{n} '
              f'| independent guide oracle: {sum(r["guide_oracle"] for r in evaluated)}/{n} '
              '(POST-HOC ONLY)')
        for name in method_order:
            arr=[r for r in evaluated if name in r['selected']]
            if not arr:continue
            correct=sum(bool(r['correctness'][name]) for r in arr)
            repaired=sum(bool(r['correctness'][name]) and not bool(r['correctness']['baseline']) for r in arr)
            damaged=sum(not bool(r['correctness'][name]) and bool(r['correctness']['baseline']) for r in arr)
            print(f'{name:23s} {correct}/{len(arr)} '
                  f'({100*correct/len(arr):5.1f}%) fixes={repaired} damaged={damaged}')
    print('Compute:',vars(lm.usage),'elapsed',round(time.monotonic()-begin,1),'seconds')
    print('IMPORTANT: sample-direction can reinforce correlated wrong answers. '
          'Same candidate pool for all graph methods; GUIDE vote uses fewer calls. '
          'This is selection-only, not guided generation. No gold enters inference.')
    print('Saved:',str(Path(args.output).resolve()))

if __name__=='__main__':
    main()
