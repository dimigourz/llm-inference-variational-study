#!/usr/bin/env python3
"""Question-grounded energy over complete trajectories from frozen Qwen.

Goal
----
A controlled ablation of a QUESTION-DEPENDENT external-potential term added
on top of the earlier answer + independent-sampling direction + nonlocal graph
free energy. ALL methods rank the SAME candidate trajectories. Training: none.

The question potential uses counterfactual question sensitivity, not a self-
reported TRUE/FALSE judgment. For the reasoning body r_i of trajectory i:

  G_path(i) = mean_k [ mean_log P_theta(r_i | real question)
                     - mean_log P_theta(r_i | changed question k) ]

A second diagnostic measures whether the answer-option distribution under r_i
changes when only the question is modified:

  G_answer(i) = mean_k log[P_theta(option_i | Q, r_i)
                           / P_theta(option_i | Q_k, r_i)]

  G_i = (1 - mix) * zscore(G_path) + mix * zscore(G_answer)

We minimize the same simplex energy used by earlier code, adding +w_Q * G_i to
its positive unary benefit. This is a PROXY for relevance to original question,
NOT evidence that a path satisfies the question. Lexical copying, imperfect
counterfactuals, correlated mistakes, and answer leakage from the reasoning body
can all make the score misleading. We record every modified question and include
shuffled and reversed question-score controls.

The question itself is ALREADY in the standard Qwen prompt; this experiment tests
whether an explicit CONTRASTIVE term adds value. It works on the same multiple-
choice math, logic, planning, programming, science and factual benchmark;
no domain-specific equation solver is used.

Requires in this same folder:
  qwen_complete_trajectory_search_scoring_fixed.py
  qwen_sampled_direction_nonlocal_parser_fixed.py

Example:
  python qwen_question_grounded_energy.py --self-test
  python qwen_question_grounded_energy.py --model Qwen/Qwen2.5-1.5B \\
    --questions 2 --guide-samples 6 --branches 3 --completions 2 \\
    --candidate-samples 6 --show-paths --output qwen_question_grounding_2.json

Gold answers are used ONLY after all policies have been selected. No accuracy
claim is made from parser/numerical self-tests; real Qwen must be run on a GPU.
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
import qwen_sampled_direction_nonlocal_parser_fixed as sd

LABELS = 'ABCD'

# General-purpose, deterministic changes to clauses in the original question.
# These are NOT semantically guaranteed to be valid counterfactual questions.
_RELATIONS = [
    (r'\bthree[- ]quarters\b', 'one-quarter'),
    (r'\bone[- ]quarter\b', 'three-quarters'),
    (r'\btwice\b', 'half'),
    (r'\bdoubles\b', 'halves'),
    (r'\bdouble\b', 'halve'),
    (r'\bmore\b', 'less'),
    (r'\bless\b', 'more'),
    (r'\bbefore\b', 'after'),
    (r'\bafter\b', 'before'),
    (r'\bclosed\b', 'open'),
    (r'\bopen\b', 'closed'),
    (r'\bno\s+(?=[a-z])', 'some '),
    (r'\ball\b', 'some'),
    (r'\bsome\b', 'all'),
    (r'\bincreases\b', 'decreases'),
    (r'\bdecreases\b', 'increases'),
    (r'\brigid\b', 'flexible'),
    (r'\bconstant\b', 'changing'),
    (r'\bnot\b', ''),
]
_SPELLED = {'one':'two', 'two':'three', 'three':'four', 'four':'five',
            'five':'six', 'six':'seven', 'twelve':'eleven'}


def question_counterfactuals(question: str, max_variants: int = 3):
    """Return (modified_question, edit_description); no LLM, labels, or gold.

    Prefer altering explicitly stated conditions. Only one condition is
    modified per counterfactual. Do NOT perturb options or answer references.
    The generated variants and their semantic quality must be inspected.
    """
    if max_variants <= 0:
        return []
    q = question.strip()
    candidate = []
    seen = {q.casefold()}
    def add(mod, desc, rank):
        if mod != q and mod.casefold() not in seen:
            seen.add(mod.casefold())
            candidate.append((rank, len(candidate), mod, desc))

    # Favor an explicit time/amount condition if available. Numeric edits are
    # deliberately modest, to avoid completely unrelated questions.
    for match in re.finditer(r'(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)(?![A-Za-z0-9.])', q):
        src = match.group(1)
        val = float(src)
        if not math.isfinite(val):
            continue
        new_val = (val + 1) if (val < 5) else (val - 1)
        if src.isdigit():
            dst = str(int(new_val))
        else:
            dst = f'{new_val:g}'
        mod = q[:match.start(1)] + dst + q[match.end(1):]
        surrounding = q[max(0, match.start()-12):min(len(q),match.end()+16)].lower()
        priority = 0 if re.search(r'year|day|week|month|before|after|hour|percent|%', surrounding) else 2
        add(mod, f'number: {src} -> {dst}', priority)

    for pat, repl in _RELATIONS:
        m = re.search(pat, q, flags=re.IGNORECASE)
        if m is not None:
            mod = q[:m.start()] + repl + q[m.end():]
            add(mod, f'relation: {m.group(0)!r} -> {repl!r}', 0)

    for src, dst in _SPELLED.items():
        m = re.search(r'\b'+src+r'\b', q, flags=re.IGNORECASE)
        if m is not None:
            mod = q[:m.start()] + dst + q[m.end():]
            add(mod, f'number-word: {src} -> {dst}', 1)

    candidate.sort(key=lambda e: (e[0],e[1]))
    return [(mod, desc) for _,_,mod,desc in candidate[:max_variants]]


def prompt_with_question(item, new_question):
    changed = dict(item)
    changed['question'] = new_question
    return core.base_prompt(changed)


def question_potential(lm, item, paths, variants, mix=0.3):
    """Compute question-specific differences for all candidate paths.

    All probabilities are scored with fixed candidate reasoning; changed
    questions are used only as counterfactual probes, NEVER shown during
    candidate generation. A path need not be TRUE to have high grounding.
    """
    n = len(paths)
    if not variants:
        return dict(path_raw=[0.]*n, answer_raw=[0.]*n,
                    grounding_z=[0.]*n, path_z=[0.]*n, answer_z=[0.]*n,
                    per_counterfactual=[[] for _ in range(n)], active=False)
    true_prompt = core.base_prompt(item)
    other_prompts = [prompt_with_question(item, q) for q, _ in variants]
    ps = []
    ans = []
    per = []
    for path in paths:
        # Remove explicit final label so the model is not rewarded for simply
        # copying its answer option. Implicit answer mentions still remain.
        body = sd.strip_answer_robust(path['trajectory'])
        if not body:
            ps.append(0.0);ans.append(0.0);per.append([]);continue
        # Same continuation under the real Q and under each modified Q.
        origin_lp = lm.logprob(true_prompt, body)
        option = path['prediction']
        if not isinstance(option, str) or option not in LABELS:
            ps.append(0.0);ans.append(0.0);per.append([]);continue
        origin_answer = lm.choice_probs(true_prompt + body + '\nFinal answer: ')
        origin_answer_lp = math.log(max(1e-10,origin_answer[option]))
        diffs = []
        answer_diffs = []
        details = []
        for other in other_prompts:
            perturbed_lp = lm.logprob(other, body)
            other_answer = lm.choice_probs(other + body + '\nFinal answer: ')
            perturbed_answer_lp = math.log(max(1e-10,other_answer[option]))
            dl = float(origin_lp - perturbed_lp)
            da = float(origin_answer_lp - perturbed_answer_lp)
            diffs.append(dl);answer_diffs.append(da)
            details.append(dict(path_logprob_difference=dl, option_logprob_difference=da))
        ps.append(float(np.mean(diffs)))
        ans.append(float(np.mean(answer_diffs)))
        per.append(details)
    ps_z = core.score_z(ps)
    an_z = core.score_z(ans)
    g_z = (1.-mix)*ps_z + mix*an_z
    return dict(path_raw=ps, answer_raw=ans, path_z=ps_z.tolist(),
                answer_z=an_z.tolist(), grounding_z=g_z.tolist(),
                per_counterfactual=per, active=True)


def select_question_policies(paths, features, dir_vec, args, grounding, item_id):
    n=len(paths)
    if not n:return {},{}
    a=core.score_z([f['answer_raw'] for f in features])
    ell=core.score_z([p['path_mean_logp'] for p in paths])
    d=core.score_z([sd.cos(f['delta_distribution'],dir_vec) for f in features])
    j=sd.graph_interactions(paths,features)
    b=args.answer_weight*a + args.likelihood_weight*ell + args.direction_weight*d
    gz=np.asarray(grounding['grounding_z'],float)
    # If no usable counterfactual, all Q policies mathematically reduce to
    # the old objective. We explicitly record this as inactive/abstention.
    rng=np.random.default_rng(core.stable_seed(args.seed,item_id,'shuffle_grounding'))
    shuffled=gz.copy();rng.shuffle(shuffled)
    specs=[
        ('answer_likelihood', args.answer_weight*a+args.likelihood_weight*ell,0.,0.),
        ('answer_question', args.answer_weight*a+args.likelihood_weight*ell+args.question_weight*gz,0.,0.),
        ('direction_nonlocal',b,args.kappa,0.),
        ('full_question', b+args.question_weight*gz,args.kappa,0.),
        ('full_question_spectral', b+args.question_weight*gz,args.kappa,args.spectral_tau),
        ('shuffled_question',b+args.question_weight*shuffled,args.kappa,0.),
        ('reversed_question',b-args.question_weight*gz,args.kappa,0.),
        ('path_grounding_only', b+args.question_weight*np.asarray(grounding['path_z']),args.kappa,0.),
        ('answer_grounding_only', b+args.question_weight*np.asarray(grounding['answer_z']),args.kappa,0.),
    ]
    policies={}
    for name,benefit,k,tau in specs:
        policies[name] = sd.policy_for(paths,benefit,j,args,
            f'{item_id}:matched_optimizer_starts',kappa=k,tau=tau)
    return policies,dict(question_utility_z=gz.tolist(),base_utility=b.tolist(),
                         question_shuffled_z=shuffled.tolist(),J=j.tolist())


def self_test():
    core.self_test()
    sd.self_test()
    br=core.BUILTIN[0]['question']
    cf=question_counterfactuals(br,3)
    assert cf and all(q != br for q,_ in cf)
    assert any('year' in q for q,_ in cf)
    assert any('three-quarters' not in q for q,_ in question_counterfactuals(br,8))
    # Apply uniformly across unrelated domains, with no answer/gold used.
    for domain in ['math','logic','grounded_factual','planning','code','science']:
        q=next(x['question'] for x in core.BUILTIN if x['domain']==domain)
        variants=question_counterfactuals(q,3)
        assert variants, (domain,q)
        assert all(variant != q for variant,_ in variants)
    item=dict(core.BUILTIN[0]);prompt=prompt_with_question(item,cf[0][0])
    assert cf[0][0] in prompt and 'Options:' in prompt
    item['answer']='A'
    assert prompt_with_question(item,cf[0][0]) == prompt, 'Gold leakage'
    assert not question_counterfactuals(br,0)
    paths=[dict(trajectory='After 3 years she has 975 dollars.',prediction='C',
                branch=1,path_mean_logp=-.4),
           dict(trajectory='She has 525 dollars.',prediction='A',
                branch=2,path_mean_logp=-.6)]
    class Mock:
        def logprob(self, prompt, text):
            return -.1 if '3 years' in prompt and '3 years' in text else -.8
        def choice_probs(self, prompt):
            return {x:.25 for x in LABELS}
    # Mock probability diff detects a question-dependent trajectory.
    variants=[(br.replace('3 years','4 years'),'time edit')]
    gp=question_potential(Mock(),item,paths,variants,mix=0.)
    assert gp['active'] and gp['path_raw'][0]>.2 and abs(gp['path_raw'][1])<1e-9
    assert gp['grounding_z'][0]>gp['grounding_z'][1]
    empty=question_potential(Mock(),item,paths,[],mix=.3)
    assert not empty['active'] and empty['grounding_z']==[0.,0.]
    args=argparse.Namespace(seed=23,answer_weight=1.0,likelihood_weight=.4,
         direction_weight=.6,question_weight=1.0,kappa=.2,spectral_tau=.1,
         temperature=.8)
    features=[dict(answer_raw=-1.,delta_distribution=[-.1,0,.1,0]),
              dict(answer_raw=-1.,delta_distribution=[.1,0,-.1,0])]
    chosen,diag=select_question_policies(paths,features,np.array([-.1,0,.1,0]),args,gp,'mock')
    assert chosen['full_question']['prediction'] in LABELS
    assert len(chosen)==9
    assert all('q' in val and abs(sum(val['q'])-1)<1e-9 for val in chosen.values())
    print('SELF-TEST PASSED: counterfactual question edits (six domains), gold isolation, '
          'contrastive path/answer signals, question energy, shuffle/reversal controls.')


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--model',default='Qwen/Qwen2.5-1.5B')
    ap.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--input',default='')
    ap.add_argument('--domains',default='')
    ap.add_argument('--questions',type=int,default=2)
    ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--branches',type=int,default=3)
    ap.add_argument('--completions',type=int,default=2)
    ap.add_argument('--guide-samples',type=int,default=6)
    ap.add_argument('--candidate-samples',type=int,default=6,
                    help='Independent HOLDOUT trajectories; disjoint from guide pool')
    ap.add_argument('--completion-tokens',type=int,default=144)
    ap.add_argument('--step-tokens',type=int,default=64)
    ap.add_argument('--prior-strength',type=float,default=2.)
    ap.add_argument('--answer-weight',type=float,default=1.)
    ap.add_argument('--likelihood-weight',type=float,default=.4)
    ap.add_argument('--direction-weight',type=float,default=.65)
    ap.add_argument('--question-weight',type=float,default=1.)
    ap.add_argument('--grounding-answer-mix',type=float,default=.3)
    ap.add_argument('--counterfactuals',type=int,default=2,
                    help='Maximum generic edits to original question for contrastive scoring')
    ap.add_argument('--kappa',type=float,default=.6)
    ap.add_argument('--spectral-tau',type=float,default=.5)
    ap.add_argument('--temperature',type=float,default=.8)
    ap.add_argument('--seed',type=int,default=20261122)
    ap.add_argument('--show-paths',action='store_true')
    ap.add_argument('--output',default='qwen_question_grounding_results.json')
    args=ap.parse_args()
    if args.self_test:
        self_test();return
    if (args.questions<0 or args.guide_samples<1 or args.branches<2 or args.completions<1 or
        args.candidate_samples<0 or args.counterfactuals<0 or args.temperature<=0 or
        not (0<=args.grounding_answer_mix<=1)):
        ap.error('Bad counts or temperature; 0 <= grounding-answer-mix <= 1 required')
    rows=core.read_items(args)
    if not rows:
        raise SystemExit('No items found')
    if any('options' not in row for row in rows):
        raise SystemExit('Pilot requires multiple-choice A/B/C/D; same mechanism across domains')
    lm=core.QwenFrozen(args.model,args.device,args.threads)
    results=[];start=time.monotonic()
    names=['baseline','guide_vote','candidate_vote','answer_likelihood',
           'answer_question','direction_nonlocal','full_question',
           'full_question_spectral','shuffled_question','reversed_question',
           'path_grounding_only','answer_grounding_only']
    for qi,item in enumerate(rows,1):
        before=vars(lm.usage).copy()
        print(f'\n[{qi}/{len(rows)}] {item["domain"]}: {item["question"][:125]}',flush=True)
        original=core.baselines(lm,item,args)
        p0_d=lm.choice_probs(core.base_prompt(item)+'\nFinal answer: ')
        p0=sd.normalize([p0_d[a] for a in LABELS])
        guides=sd.independent_samples(lm,item,args,'guide',args.guide_samples)
        p_sample,direction,counts=sd.estimated_direction(p0,guides,args.prior_strength)
        first,paths,holdout=sd.candidate_pool(lm,item,args)
        cfs=question_counterfactuals(item['question'],args.counterfactuals)
        selected={'baseline':dict(prediction=original['prediction'])}
        explicit=[r['prediction'] for r in guides if r['source']=='explicit']
        selected['guide_vote']=dict(prediction=sd.choose_vote(explicit,original['prediction']))
        if paths:
            features=sd.posterior_features(lm,item,paths,p0,direction)
            grounding=question_potential(lm,item,paths,cfs,args.grounding_answer_mix)
            policies,diag=select_question_policies(paths,features,direction,args,grounding,item['id'])
            selected.update(policies)
            selected['candidate_vote']=dict(prediction=sd.choose_vote(
                [p['prediction'] for p in paths],original['prediction']))
        else:
            features=[];grounding={};diag={}
            for name in names[2:]:selected[name]=dict(prediction=original['prediction'])
        # Inference is complete. Only NOW is gold consulted.
        gold=item.get('answer')
        correctness={name:core.evaluate(gold,row['prediction']) for name,row in selected.items()}
        candidate_oracle=any(core.evaluate(gold,p['prediction']) for p in paths) if gold is not None else None
        guide_oracle=any(r['source']=='explicit' and core.evaluate(gold,r['prediction'])
                         for r in guides) if gold is not None else None
        print(f'  baseline={original["prediction"]} candidate_paths={len(paths)} '
              f'candidate_oracle={candidate_oracle} guide_oracle_explicit={guide_oracle} '
              f'guide_counts={dict(zip(LABELS,counts.astype(int).tolist()))}',flush=True)
        for q,desc in cfs:
            print(f'  QUESTION COUNTERFACTUAL [{desc}]: {q[:190]}',flush=True)
        for name in names:
            if name not in selected:continue
            row=selected[name]
            verdict='CORRECT' if correctness[name] is True else ('wrong' if correctness[name] is False else 'UNSCORED')
            qstring=f' qmax={max(row["q"]):.3f}' if 'q' in row else ''
            print(f'  {name:25s} {row["prediction"]} {verdict}{qstring}',flush=True)
        if args.show_paths:
            for idx,path in enumerate(paths):
                g=grounding.get('grounding_z',[0.]*len(paths))[idx]
                graw=grounding.get('path_raw',[0.]*len(paths))[idx]
                print(f'    PATH {idx+1} [{path["origin"]}] answer={path["prediction"]} '
                      f'Q_score(z)={g:+.3f} Q_path_logp_delta={graw:+.4f} '
                      f'correct_POST_HOC={core.evaluate(gold,path["prediction"])}',flush=True)
                print('      '+path['trajectory'][:240].replace('\n',' / '),flush=True)
        else:
            if paths:
                keyinds={n:row.get('index') for n,row in selected.items() if 'index' in row}
                print(f'  selected_path_indices={keyinds}',flush=True)
        after=vars(lm.usage).copy()
        usage={k:after[k]-before[k] for k in before}
        results.append(dict(id=item['id'],domain=item['domain'],question=item['question'],
            options=item.get('options'),gold=gold,baseline=original,guide=guides,
            candidate_paths=paths,guide_counts=counts.tolist(),p0=p0.tolist(),
            p_sample=p_sample.tolist(),sample_direction=direction.tolist(),
            question_counterfactuals=[dict(question=q,edit=d) for q,d in cfs],
            grounding=grounding,features=features,diagnostics=diag,selected=selected,
            correctness=correctness,candidate_oracle=candidate_oracle,
            guide_oracle=guide_oracle,usage=usage))
        Path(args.output).write_text(json.dumps(dict(config=vars(args),results=results,
            total_usage=vars(lm.usage),elapsed_s=time.monotonic()-start),indent=2))
        print(f'  saved {args.output}',flush=True)
    print('\n========== QUESTION-GROUNDED ENERGY (same candidates for all methods) ==========',flush=True)
    scored=[r for r in results if r['gold'] is not None]
    if scored:
        n=len(scored)
        print(f'Candidate oracle: {sum(r["candidate_oracle"] for r in scored)}/{n} '
              '| POST-HOC ONLY',flush=True)
        for name in names:
            k=sum(r['correctness'].get(name) is True for r in scored)
            fixed=sum((r['correctness']['baseline'] is False and
                       r['correctness'].get(name) is True) for r in scored)
            harmed=sum((r['correctness']['baseline'] is True and
                       r['correctness'].get(name) is False) for r in scored)
            print(f'  {name:25s}: {k}/{n} ({100*k/n:.1f}%) '
                  f'wrong->correct={fixed} correct->wrong={harmed}',flush=True)
    print('Question score is a contrastive LIKELIHOOD SIGNAL, not evidence of truth. '
          'A correctly minimized energy may still select the wrong answer.',flush=True)
    print('Use the same candidate pool to compare policies; guide samples do not '
          'enter candidate pool. Counterfactuals may be semantically imperfect.',flush=True)
    print('Usage:',vars(lm.usage),'elapsed_s:',round(time.monotonic()-start,1),flush=True)
    print('Saved:',args.output,flush=True)

if __name__=='__main__':
    main()
