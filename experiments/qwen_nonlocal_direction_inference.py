#!/usr/bin/env python3
"""Answer + NONLOCAL + DIRECTION optimization for frozen Qwen (cross-domain MC test).

Requires the previously supplied qwen_complete_trajectory_search_scoring_fixed.py
in the same directory. This is *not* a trained verifier or proven truth energy.

At inference, collect complete trajectories. For each path i compute:
 p0(a) = model probability of option a without reasoning,
 p1_i(a) = probability after the FIRST reasoning step,
 p2_i(a) = probability after its COMPLETE reasoning, with explicit letter
           conclusions removed so next-token scores don't trivially copy them.

 Answer A_i = standardized log p2_i(chosen answer)
 Direction D_i = standardized [log(p2_i(chosen)/p0(chosen))
       - regret * sum of decreases in log probability along p0 -> p1 -> p2].
 Nonlocal J_ij = cosine between probability-change vectors (p2_i-p0),
       EXCLUDING same-first-branch pairs; positive = similar belief change,
       negative = divergent change, NOT logical entailment.

 Optimize F(q) = -sum_i q_i [w_A A_i + w_L L_i + w_D D_i]
       + T sum_i q_i log(q_i) - (kappa/2) q^T J q
       + (tau/2) q^T K_graph q,
 on the probability simplex, then select argmax q. The spectral term uses the
 graph Laplacian eigenvalues g(lambda)=lambda^2/(1+lambda).

 Ablations: likelihood, answer_only, answer_direction, answer_nonlocal,
 full, full_spectral, shuffled_nonlocal, reversed_direction, majority vote,
 independent extra sampling. Gold labels never enter selection.

 CAUTION: D is a measure of model *self-belief motion*, not actual correctness.
 Popular wrong answers can be reinforced by J. Score weights are NOT calibrated.

Usage:
  python qwen_nonlocal_direction_inference.py --self-test
  python qwen_nonlocal_direction_inference.py --model Qwen/Qwen2.5-1.5B \\
      --questions 2 --branches 3 --completions 2 --show-paths
  python qwen_nonlocal_direction_inference.py --questions 6 --output nonlocal_6.json
"""
from __future__ import annotations
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np

import qwen_complete_trajectory_search_scoring_fixed as core


def path_posterior_features(lm, item, paths, regret=0.7):
    """Score probability motion of answers, not text similarity.

    Returns raw feature arrays and per-path diagnostics. None of this uses gold.
    """
    if 'options' not in item:
        raise ValueError('Pilot requires choices A-D; open-ended posterior is a future experiment.')
    labels='ABCD'
    p=core.base_prompt(item)
    prior=lm.choice_probs(p+'\nFinal answer: ')
    p0=np.array([prior[k] for k in labels], dtype=float)
    rows=[]
    for path in paths:
        first=core.strip_answer_for_confidence(path['first_step'])
        full=core.strip_answer_for_confidence(path['trajectory'])
        pm=lm.choice_probs(p+first+'\nFinal answer: ')
        pe=lm.choice_probs(p+full+'\nFinal answer: ')
        p1=np.array([pm[k] for k in labels],float)
        p2=np.array([pe[k] for k in labels],float)
        ai=labels.index(path['prediction'])
        lp=np.log(np.clip([p0[ai],p1[ai],p2[ai]],1e-8,1))
        reversals=sum(max(0,float(lp[t]-lp[t+1])) for t in range(2))
        direction=float(lp[2]-lp[0] - regret*reversals)
        rows.append(dict(answer_prob_prior=float(p0[ai]),
                         answer_prob_first=float(p1[ai]),
                         answer_prob_final=float(p2[ai]),
                         answer_raw=float(lp[2]),
                         direction_raw=direction,
                         reversal_penalty=float(reversals),
                         prior_distribution=p0.tolist(),
                         mid_distribution=p1.tolist(),
                         final_distribution=p2.tolist(),
                         delta_distribution=(p2-p0).tolist()))
    return rows


def posterior_nonlocal(paths,features):
    n=len(paths);j=np.zeros((n,n),float)
    shift=[np.asarray(x['delta_distribution'],float) for x in features]
    for i in range(n):
        for k in range(i+1,n):
            # Paths derived from the SAME forced first step are not treated
            # as independent observations.
            if paths[i]['branch']==paths[k]['branch']:continue
            ni=float(np.linalg.norm(shift[i]));nk=float(np.linalg.norm(shift[k]))
            if min(ni,nk)<1e-7:continue
            cosine=float(np.dot(shift[i],shift[k])/(ni*nk))
            j[i,k]=j[k,i]=np.clip(cosine,-1,1)
    return j


def find_policies(paths,feats,args):
    n=len(paths)
    a=core.score_z([f['answer_raw'] for f in feats])
    d=core.score_z([f['direction_raw'] for f in feats])
    l=core.score_z([p['path_mean_logp'] for p in paths])
    j=posterior_nonlocal(paths,feats)
    b_answer=args.answer_weight*a
    b_base=b_answer+args.likelihood_weight*l
    b_full=b_base+args.direction_weight*d

    def solve(b,kappa,tau,jmat,tag):
        q,e,eigen=core.minimize_energy(b,jmat,args.temperature,kappa,tau,
                                      core.stable_seed(args.seed,'nonlocal',tag))
        return int(np.argmax(q)),dict(q=q.tolist(),energy=e,eigenvalues=eigen)

    rng=np.random.default_rng(core.stable_seed(args.seed,'permuted_nonlocal'))
    pairs=np.triu_indices(n,1)
    perm=j[pairs].copy();rng.shuffle(perm)
    j_shuffled=np.zeros((n,n));j_shuffled[pairs]=perm
    j_shuffled[(pairs[1],pairs[0])]=perm

    results={}
    for name,b,k,ta,jm in [
        ('answer_only',b_answer,0.,0.,j),
        ('answer_likelihood',b_base,0.,0.,j),
        ('answer_direction',b_full,0.,0.,j),
        ('answer_nonlocal',b_base,args.kappa,0.,j),
        ('full',b_full,args.kappa,0.,j),
        ('full_spectral',b_full,args.kappa,args.spectral_tau,j),
        ('shuffled_nonlocal',b_full,args.kappa,0.,j_shuffled),
        ('reversed_direction',b_base-args.direction_weight*d,args.kappa,0.,j),
    ]:
        idx,info=solve(b,k,ta,jm,name)
        results[name]=dict(index=idx,prediction=paths[idx]['prediction'],**info)
    results['likelihood']=dict(index=int(np.argmax(l)),prediction=paths[int(np.argmax(l))]['prediction'])
    # Majority over paths, tied by highest mean log likelihood. Preserve a true control.
    from collections import Counter
    votes=Counter(p['prediction'] for p in paths)
    m=max(votes.values());winning={x for x,v in votes.items() if v==m}
    vote_idx=max((i for i,p in enumerate(paths) if p['prediction'] in winning),key=lambda i:l[i])
    results['path_vote']=dict(index=vote_idx,prediction=paths[vote_idx]['prediction'])
    scores=dict(answer_z=a.tolist(),direction_z=d.tolist(),likelihood_z=l.tolist(),
                total_unary=b_full.tolist(),nonlocal_j=j.tolist(),prior_distribution=feats[0]['prior_distribution'])
    return results,scores


def evaluate(gold,pred):
    return core.evaluate(gold,pred)


def self_test():
    core.self_test()
    paths=[dict(branch=1,prediction='A',path_mean_logp=-.5),
           dict(branch=1,prediction='A',path_mean_logp=-.8),
           dict(branch=2,prediction='C',path_mean_logp=-.7),
           dict(branch=3,prediction='C',path_mean_logp=-.4)]
    shifts=[[.3,-.1,-.1,-.1],[.2,-.1,-.05,-.05],[-.1,-.1,.3,-.1],[-.1,-.1,.3,-.1]]
    feats=[dict(answer_raw=x,direction_raw=y,delta_distribution=s,
                prior_distribution=[.25]*4)
           for x,y,s in zip([-.2,-.5,-.3,-.8],[1.,.5,.1,-.3],shifts)]
    j=posterior_nonlocal(paths,feats)
    assert j[0,1]==0 and j[2,3]>0.99 # same-branch suppressed; distinct branches compared
    assert j[0,2]<0 and j[0,3]<0
    class Args:pass
    args=Args();args.answer_weight=1.0;args.likelihood_weight=.4
    args.direction_weight=.65;args.kappa=.6;args.temperature=.8
    args.spectral_tau=.5;args.seed=12
    res,sc=find_policies(paths,feats,args)
    assert len(res)==10
    for name,policy in res.items():
        assert policy['prediction'] in 'AC'
        if 'q' in policy:
            assert abs(sum(policy['q'])-1)<1e-8 and all(x>=0 for x in policy['q'])
    assert np.allclose(j,np.asarray(j).T)
    assert np.max(np.abs(np.diag(j)))==0
    # Fake LM to verify no label leak and direction computation.
    class FakeLM:
        def choice_probs(self,prompt):
            if 'Step two' in prompt:return dict(A=.1,B=.2,C=.6,D=.1)
            if 'Step one' in prompt:return dict(A=.2,B=.2,C=.5,D=.1)
            return dict(A=.4,B=.2,C=.3,D=.1)
    item=core.BUILTIN[0]
    fakepaths=[dict(first_step='Step one',trajectory='Step one\nStep two\nFinal answer: C',prediction='C')]
    parsed=path_posterior_features(FakeLM(),item,fakepaths)
    assert abs(parsed[0]['answer_prob_prior']-.3)<1e-8
    assert abs(parsed[0]['answer_prob_first']-.5)<1e-8
    assert abs(parsed[0]['answer_prob_final']-.6)<1e-8
    print('NONLOCAL+DIRECTION SELF-TEST PASSED: posterior stages, nonlocal edges, simplex energy, ablations, no gold in selection.')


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
    ap.add_argument('--step-tokens',type=int,default=64)
    ap.add_argument('--completion-tokens',type=int,default=144)
    ap.add_argument('--matched-extra',type=int,default=3)
    ap.add_argument('--no-extra',action='store_true')
    ap.add_argument('--answer-weight',type=float,default=1.0)
    ap.add_argument('--likelihood-weight',type=float,default=.4)
    ap.add_argument('--direction-weight',type=float,default=.65)
    ap.add_argument('--regret',type=float,default=.7)
    ap.add_argument('--kappa',type=float,default=.6)
    ap.add_argument('--spectral-tau',type=float,default=.5)
    ap.add_argument('--temperature',type=float,default=.8)
    ap.add_argument('--seed',type=int,default=20261122)
    ap.add_argument('--show-paths',action='store_true')
    ap.add_argument('--output',default='qwen_nonlocal_direction_results.json')
    args=ap.parse_args()
    if args.self_test:return self_test()
    if args.questions<0 or args.branches<2 or args.completions<1 or args.temperature<=0:
        ap.error('Require questions>=0, branches>=2, completions>=1, temperature>0')
    rows=core.read_items(args)
    if not rows:raise SystemExit('No questions selected')
    if any('options' not in x for x in rows):
        raise SystemExit('This controlled posterior implementation requires A/B/C/D options. All six built-in domains supported.')
    lm=core.QwenFrozen(args.model,args.device,args.threads)
    start=time.monotonic();results=[]
    modes=['baseline','likelihood','answer_only','answer_likelihood','answer_direction','answer_nonlocal',
           'full','full_spectral','shuffled_nonlocal','reversed_direction','path_vote','extra_sampling']
    for it,item in enumerate(rows,1):
        print(f'\n[{it}/{len(rows)}] {item["domain"]}: {item["question"][:115]}',flush=True)
        before=vars(lm.usage).copy()
        baseline=core.baselines(lm,item,args)
        first,paths=core.branch_pool(lm,item,args)
        if not paths:
            print('  NO VALID PATHS; abstaining',flush=True)
            continue
        features=path_posterior_features(lm,item,paths,args.regret)
        policies,diag=find_policies(paths,features,args)
        selected={'baseline':dict(prediction=baseline['prediction'])}
        selected.update(policies)
        if not args.no_extra:
            ex=core.extra_sampling(lm,item,args,baseline,args.matched_extra)
            selected['extra_sampling']=dict(prediction=ex['prediction'],samples=ex['samples'])
        # Gold is never used until after all candidates and selections are fixed.
        gold=item.get('answer')
        correctness={name:evaluate(gold,v['prediction']) for name,v in selected.items()}
        oracle=any(evaluate(gold,p['prediction']) for p in paths) if gold is not None else None
        print(f'  baseline={baseline["prediction"]} paths={len(paths)} oracle_any_correct={oracle}',flush=True)
        for name in modes:
            if name not in selected:continue
            v=selected[name]
            prob=v.get('q')
            print(f'  {name:20s} {v["prediction"]}  {"correct" if correctness[name] else "wrong"}'+
                  (f'  selected_q={max(prob):.3f}' if prob is not None else ''),flush=True)
        if args.show_paths:
            for i,(p,f) in enumerate(zip(paths,features)):
                print(f'  path {i+1}: answer={p["prediction"]} branch={p["branch"]} '
                      f'prior={f["answer_prob_prior"]:.3f} first={f["answer_prob_first"]:.3f} '
                      f'end={f["answer_prob_final"]:.3f} direction={f["direction_raw"]:+.3f} '
                      f'correct={evaluate(gold,p["prediction"])}')
                print('    '+p['trajectory'][:240].replace('\n',' / '))
            print('  J=',np.round(diag['nonlocal_j'],2).tolist())
        after=vars(lm.usage).copy()
        usage={k:after[k]-before[k] for k in after}
        row=dict(id=item['id'],domain=item['domain'],question=item['question'],
                 gold=gold,baseline=baseline,paths=paths,features=features,
                 selected=selected,correctness=correctness,oracle_any_correct=oracle,
                 diagnostics=diag,usage=usage)
        results.append(row)
        Path(args.output).write_text(json.dumps(dict(config=vars(args),model=args.model,
                   results=results,usage=vars(lm.usage),elapsed_s=time.monotonic()-start),indent=2))
    print('\n========== NONLOCAL + DIRECTION ABLATION ==========',flush=True)
    evaluated=[r for r in results if r['gold'] is not None]
    if evaluated:
        print('oracle:',sum(r['oracle_any_correct'] for r in evaluated),'/',len(evaluated))
        for name in modes:
            subset=[r for r in evaluated if name in r['selected']]
            if not subset:continue
            n=sum(r['correctness'][name] for r in subset)
            fix=sum(r['correctness'][name] and not r['correctness']['baseline'] for r in subset)
            harm=sum(not r['correctness'][name] and r['correctness']['baseline'] for r in subset)
            print(f'{name:20s} {n}/{len(subset)} correct, wrong->right={fix}, right->wrong={harm}')
    print('Calls:',vars(lm.usage),'elapsed',round(time.monotonic()-start,1),'s')
    print('NOTE: directional confidence is NOT a truth signal; correlated false branches can score well.')
    print('Saved:',args.output)

if __name__=='__main__':main()
