#!/usr/bin/env python3
"""Generic inference-time population search for a FROZEN Qwen causal LM.

Not a correctness oracle. Uses NO domain-specific solver and NEVER consults gold
until after generation, scoring, and answer selection. Supports arbitrary
questions and free-form answers; optional A/B/C/D choices for benchmarking.

A population is generated, scored and ITERATIVELY REVISED. At every search round
we minimize a heuristic free energy on the simplex:

    F(q;Q) = -sum_i q_i [z(answer_logp_i) + eta*z(path_logp_i)
                           + lambda*z(question_contrast_i)
                           + gamma*z(sample_direction_i)]
             -kappa/2 q^T J(Q) q + T sum_i q_i log(q_i)

Question contrast = mean log P(solution_i|original Q)
                  - mean log P(solution_i|question WITHHELD)
This measures question dependence, not truth. The independent guide-sample
answer embeddings define a direction away from the initial greedy answer.
Answer / reasoning embeddings give a nonlocal interaction graph; consensus may
be wrong. The algorithm uses the resulting q and graph disagreements to choose
which complete reasoning paths to revise via the SAME frozen model. This DOES
change which trajectories are generated; it is not merely final reranking.

Ablations rerank the same final candidate pool; for a *search* ablation rerun
with --search-policy answer_only / no_question / no_direction / no_nonlocal.
A matched independent-sampling baseline is measured by generated output tokens
(does NOT equalize scoring FLOPs, prefill or wall time).

Requires in same directory: qwen_complete_trajectory_search_scoring_fixed.py
Requires numpy, torch, transformers for real checkpoint (self-test uses mock).

  python qwen_iterative_question_nonlocal.py --self-test
  python qwen_iterative_question_nonlocal.py --model Qwen/Qwen2.5-1.5B \\
      --questions 2 --guides 4 --initial 4 --rounds 2 --expansions 2 \\
      --max-new-tokens 128 --show-paths --output iterative_pilot.json

A lower energy or optimized q is NEVER a calibrated correctness probability.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
import numpy as np

import qwen_complete_trajectory_search_scoring_fixed as core

LETTERS='ABCD'
EXPLICIT_CHOICE=re.compile(
    r'(?i)\b(?:the\s+)?(?:(?:correct|final)\s+)?answer\s*(?:is|:)\s*'
    r'(?:[-–—]\s*)?(?:option\s*)?[\[(]?\s*([A-D])\s*[\])]?(?=\W|$)')
OPTION_LINE=re.compile(r'(?im)^\s*([A-D])\s*[).:]\s*(?:\$\s*)?[-+]?\d[\d,.]*\s*$')
FINAL_ANSWER=re.compile(r'(?im)^\s*(?:final\s+answer|answer)\s*:\s*(.+?)\s*$')


def norm(v):
    v=np.asarray(v,dtype=float)
    return v/max(float(np.linalg.norm(v)),1e-12)


def cosine(a,b):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    den=float(np.linalg.norm(a)*np.linalg.norm(b))
    return 0.0 if den<1e-10 else float(np.clip(a@b/den,-1.,1.))


def normalize_answer(s):
    s=str(s or '').strip().lower()
    return re.sub(r'\s+',' ',re.sub(r'[\s\.,;:!?]+$','',s))


def question_prompt(item):
    # The only item fields visible to inference: 'question', 'options'.
    return core.base_prompt(item)


def withheld_prompt(item):
    # Preserve the format and MC options, but not the actual QUESTION.
    # This is a universal ablation rather than a domain-specific counterfactual.
    x={'question':'[question withheld]'}
    if 'options' in item:x['options']=item['options']
    return core.base_prompt(x)


def sanitize_solution(s):
    # Raw completion from BASE Qwen often drifts into the next unrelated test.
    s=core.clean_generation(str(s)).strip()
    match=FINAL_ANSWER.search(s)
    if match:
        s=s[:match.end()].strip()
    return s[:5500]


def parse_answer(body,item):
    """Label or free-text parsing. Never uses gold. If unknown, record fallback."""
    body=sanitize_solution(body)
    if 'options' in item:
        hits=[(m.start(),m.group(1).upper()) for m in EXPLICIT_CHOICE.finditer(body)]
        hits += [(m.start(),m.group(1).upper()) for m in OPTION_LINE.finditer(body)]
        hits += [(m.start(),m.group(1).upper()) for m in re.finditer(
            r'(?im)^\s*(?:final\s+answer|answer)\s*:\s*\(?([A-D])\)?\b',body)]
        if hits:return max(hits)[1],'explicit'
        # Accept exact final option text, not substring/token matches.
        final=FINAL_ANSWER.findall(body)
        if final:
            f=normalize_answer(final[-1])
            for label,txt in item['options'].items():
                if canonical_option(f)==canonical_option(txt):return label,'explicit_option_text'
        return None,'no_explicit_choice'
    final=FINAL_ANSWER.findall(body)
    if final and final[-1].strip():return final[-1].strip()[:500],'explicit'
    lines=[x.strip() for x in body.splitlines() if x.strip()]
    if not lines:return None,'empty'
    # Open-ended model may not follow marker; last line is uncertain and is
    # diagnosed as an inferred answer rather than clean explicit evidence.
    return lines[-1][:500],'last_line'


def strip_final(body):
    s=sanitize_solution(body)
    m=FINAL_ANSWER.search(s)
    if m:s=s[:m.start()].rstrip()
    s=re.sub(r'(?im)^\s*(?:the\s+)?answer\s+is\s+(?:[-–—]\s*)?[A-D]\b.*$', '',s)
    s=OPTION_LINE.sub('',s)
    return s.strip()


def canonical_option(s):
    # Pure formatting normalization for option-text parsing, not solving.
    t=normalize_answer(s)
    return re.sub(r'(?<=\d),(?=\d)', '',re.sub(r'[$£€]', '',t)).strip()


def text_for_answer(item,label_or_text):
    if 'options' in item and label_or_text in item['options']:
        return item['options'][label_or_text]
    return str(label_or_text or '')


def stable_seed(*parts):return core.stable_seed(*parts)


def parse_candidate(lm,item,text,origin,root,parent=None):
    body=sanitize_solution(text)
    if not body:return None
    label,source=parse_answer(body,item)
    if label is None and 'options' in item:
        # A fallback is permitted for selecting a candidate, but is NOT
        # independent sampled evidence for estimating the direction.
        stripped=strip_final(body)
        probs=lm.choice_probs(question_prompt(item)+stripped+'\nFinal answer: ')
        label=max(LETTERS,key=lambda k:probs[k]);source='logit_fallback'
    if label is None:return None
    return dict(origin=origin,root=root,parent=parent,trajectory=body,
                answer=label,answer_text=text_for_answer(item,label),source=source)


def value_features(lm,item,path,baseline_answer_emb,baseline_prompt,withheld):
    p=question_prompt(item)
    full=path['trajectory']
    reasoning=strip_final(full)
    answer=path['answer']
    # These statistics use only Q, generated text and frozen-model likelihood.
    path_lp=lm.logprob(p,full)
    null_lp=lm.logprob(withheld,full)
    # Answer support is scored with the explicit answer line removed to reduce
    # the trivial shortcut of copying that line. Intermediate text can still
    # contain an implicit answer, so this is NOT correctness verification.
    answer_lp=lm.logprob(p+reasoning+'\nFinal answer: ',str(answer))
    emb=lm.embed_text('Answer: '+path['answer_text'])
    shift=emb-baseline_answer_emb
    return dict(path_logp=float(path_lp),answer_logp=float(answer_lp),
                question_contrast=float(path_lp-null_lp),
                answer_embedding=np.asarray(emb,dtype=float),
                shift=np.asarray(shift,dtype=float))


def guide_direction(paths, features, baseline_emb):
    # Independent sampled evidence. For a guide candidate, leave THAT guide
    # out of its own direction: it cannot reward itself directly.
    guides=[i for i,p in enumerate(paths) if p['origin']=='guide' and
            p['source'] in ('explicit','explicit_option_text','last_line')]
    vectors=[features[i]['answer_embedding'] for i in guides]
    by_id={i:k for k,i in enumerate(guides)}
    directions=[]
    for i in range(len(paths)):
        own=by_id.get(i,None)
        vals=[v for k,v in enumerate(vectors) if k!=own]
        if not vals:
            directions.append(np.zeros_like(baseline_emb));continue
        directions.append(np.mean(vals,axis=0)-baseline_emb)
    return np.asarray(directions,float),guides


def graph_nonlocal(paths,features,baseline_emb):
    """Question-conditioned interactions between DISTINCT roots.

    Similar semantic answer shifts from independent roots support each other;
    nearly identical full texts get a redundancy penalty. This is a heuristic,
    NOT a contradiction/entailment classifier or proof of correctness.
    """
    n=len(paths);j=np.zeros((n,n),float)
    for i in range(n):
        for k in range(i+1,n):
            if paths[i]['root']==paths[k]['root']:continue
            si=features[i]['shift'];sk=features[k]['shift']
            ans_sim=cosine(si,sk)
            duplicate=core.cosine_jaccard(paths[i]['trajectory'],paths[k]['trajectory'])
            # Q enters shifts via baseline embedding, and enters the unary
            # contrastive potential explicitly. Interaction coefficient is
            # reduced for near-duplicate trajectories, even across seeds.
            value=0.8*ans_sim*(1-duplicate)-0.6*duplicate
            j[i,k]=j[k,i]=float(np.clip(value,-1.,1.))
    return j


def score_state(paths,features,baseline_embedding,args,policy='full',shuffle_seed=None):
    n=len(paths)
    if not n:raise ValueError('Cannot score an empty trajectory population')
    direction,guides=guide_direction(paths,features,baseline_embedding)
    d_raw=np.asarray([cosine(features[i]['shift'],direction[i]) for i in range(n)])
    qraw=np.asarray([f['question_contrast'] for f in features])
    ar=np.asarray([f['answer_logp'] for f in features])
    lr=np.asarray([f['path_logp'] for f in features])
    # Standardization is within the *current candidate set*, not across
    # questions. It must not be interpreted as calibrated confidence.
    za=core.score_z(ar);zl=core.score_z(lr);zq=core.score_z(qraw);zd=core.score_z(d_raw)
    components={'answer':za,'likelihood':zl,'question':zq,'direction':zd}
    b=(args.answer_weight*za if policy=='answer_only' else
       args.answer_weight*za+args.likelihood_weight*zl)
    if policy not in ('answer_only','no_question'):
        b=b+args.question_weight*zq
    if policy not in ('answer_only','no_direction'):
        b=b+args.direction_weight*zd
    j=graph_nonlocal(paths,features,baseline_embedding)
    if policy=='shuffled_graph':
        rng=np.random.default_rng(shuffle_seed or 0)
        ii=np.triu_indices(n,1);w=j[ii].copy();rng.shuffle(w)
        jj=np.zeros_like(j);jj[ii]=w;jj[ii[1],ii[0]]=w;j=jj
    if policy=='reverse_direction':
        b=b-2*args.direction_weight*zd
    if policy=='shuffled_question':
        rng=np.random.default_rng(shuffle_seed or 0)
        zf=zq.copy();rng.shuffle(zf);b=b+args.question_weight*(zf-zq)
    kappa=0. if policy in ('answer_only','no_nonlocal') else args.kappa
    weights,energy,_=core.minimize_energy(b,j,args.temperature,kappa,0.,
                                          stable_seed(args.seed,'min',n,policy))
    return dict(q=weights,energy=float(energy),unary=b,j=j,
                components=components,question_raw=qraw,direction_raw=d_raw,
                guide_indices=guides,policy=policy)


def pick_parent_challenger(paths,state,used):
    q=state['q'];j=state['j'];n=len(paths)
    # Encourage exploration of previously unused roots, without consuming
    # truth labels or adding anything to the optimized free energy itself.
    order=sorted(range(n),key=lambda i:(float(q[i])/(1+used.get(i,0)),
                                      float(state['unary'][i])) ,reverse=True)
    parent=order[0]
    # Challenger has a different answer if possible, and is then chosen among
    # alternatives with high model support and low nonlocal agreement.
    diff=[k for k in range(n) if k!=parent and
          normalize_answer(paths[k]['answer'])!=normalize_answer(paths[parent]['answer'])]
    others=diff if diff else [k for k in range(n) if k!=parent]
    if not others:return parent,None
    challenger=max(others,key=lambda k:float(q[k])-0.35*float(j[parent,k]))
    return parent,challenger


def revision_prompt(item,parent,challenger):
    # Generic across all tasks, with NO specialized solver and NO gold.
    q=question_prompt(item)
    parent_text=parent['trajectory'][:1750]
    rival_text=challenger['trajectory'][:1250] if challenger else '[no alternative yet]'
    return (q+'\nCandidate solution to scrutinize:\n'+parent_text+
            '\n\nIndependent alternative (may also be wrong):\n'+rival_text+
            '\n\nReconsider the ORIGINAL question and every stated condition. '
            'Look for an unsupported assumption, omitted condition or an error. '
            'Neither proposed solution is guaranteed to be correct. '
            'Produce a new, complete solution rather than choosing by majority. '
            'Finish with a line exactly formatted "Final answer: <your answer>".\n'
            'Revised reasoning:\n')


def choose_vote(paths,fallback):
    # No post-hoc truth consultation; only explicitly generated answers vote.
    candidates=[p['answer'] for p in paths if p['source'] in
                ('explicit','explicit_option_text','last_line')]
    if not candidates:return fallback
    counts=Counter(normalize_answer(x) for x in candidates)
    keys={x for x,n in counts.items() if n==max(counts.values())}
    if normalize_answer(fallback) in keys:return fallback
    return next((x for x in candidates if normalize_answer(x) in keys),fallback)


def path_from_sample(lm,item,seed,max_new_tokens,origin,root,greedy=False):
    raw=lm.generate(question_prompt(item),seed,max_new_tokens,greedy=greedy,stop_on_line=False)
    return parse_candidate(lm,item,raw,origin,root)


def add_unique(paths,p):
    if p is None:return False
    # Deduplicate identical complete text, not merely identical conclusions.
    key=normalize_answer(p['trajectory'])
    if not key or any(normalize_answer(x['trajectory'])==key for x in paths):
        return False
    paths.append(p);return True


def usage_delta(now,earlier):return {k:int(now[k]-earlier[k]) for k in earlier}


def run_problem(lm,item,args):
    """One actual inference pipeline. Gold absent from ALL calls until return."""
    checkpoint=vars(lm.usage).copy()
    start=time.monotonic()
    prompt=question_prompt(item)
    null=withheld_prompt(item)
    greedy=path_from_sample(lm,item,stable_seed(args.seed,item['id'],'greedy'),
                            args.max_new_tokens,'greedy',root='greedy',greedy=True)
    if greedy is None:raise RuntimeError('Greedy produced no usable text')
    initial=[]
    add_unique(initial,greedy)
    # Guide samples are IN the pool, unlike our previous experiment where an
    # already correct guide was excluded from the selectable paths. Leave-one-
    # out directional scoring prevents a guide from directly rewarding itself.
    for ix in range(args.guides):
        p=path_from_sample(lm,item,stable_seed(args.seed,item['id'],'guide',ix),
                           args.max_new_tokens,'guide',root=f'guide_{ix}')
        add_unique(initial,p)
    for ix in range(args.initial):
        p=path_from_sample(lm,item,stable_seed(args.seed,item['id'],'initial',ix),
                           args.max_new_tokens,'initial',root=f'init_{ix}')
        add_unique(initial,p)
    if not initial:raise RuntimeError('Empty candidate population')
    initial_snapshot=[dict(p) for p in initial]
    # Embedding of the original greedy answer defines a shared reference. The
    # model may confidently start from the WRONG answer: this is only an origin.
    baseline_emb=lm.embed_text('Answer: '+greedy['answer_text'])
    paths=list(initial)
    features=[value_features(lm,item,p,baseline_emb,prompt,null) for p in paths]
    history=[]
    expanded=0
    used={}  # persistent parent-expansion counts across all rounds
    for r in range(args.rounds):
        state=score_state(paths,features,baseline_emb,args,args.search_policy,
                          stable_seed(args.seed,item['id'],'edge',r))
        round_info={'round':r+1,'before_population':len(paths),'selections':[]}
        for k in range(args.expansions):
            parent_ix,challenger_ix=pick_parent_challenger(paths,state,used)
            used[parent_ix]=used.get(parent_ix,0)+1
            parent=paths[parent_ix]
            challenger=paths[challenger_ix] if challenger_ix is not None else None
            rev=revision_prompt(item,parent,challenger)
            raw=lm.generate(rev,stable_seed(args.seed,item['id'],'rev',r,k,args.search_policy),
                            args.max_new_tokens,greedy=False,stop_on_line=False)
            child=parse_candidate(lm,item,raw,'refined',root=f'revision_{r}_{k}',parent=parent_ix)
            added=add_unique(paths,child)
            if added:
                features.append(value_features(lm,item,child,baseline_emb,prompt,null))
            round_info['selections'].append(dict(parent_index=parent_ix,
                challenger_index=challenger_ix,parent_answer=parent['answer'],
                challenger_answer=challenger['answer'] if challenger else None,
                child_answer=child['answer'] if child else None,added=added))
            # Recompute after EACH expansion: iterative, feedback-driven search.
            state=score_state(paths,features,baseline_emb,args,args.search_policy,
                              stable_seed(args.seed,item['id'],'edge',r,k))
            expanded+=1
        round_info['after_population']=len(paths)
        round_info['selected_answer']=paths[int(np.argmax(state['q']))]['answer']
        history.append(round_info)
    # Evaluate selection-only ablations on precisely the same FINAL pool.
    variants=['full','answer_only','no_question','no_direction','no_nonlocal',
              'shuffled_question','shuffled_graph','reverse_direction']
    selected={}
    state_dict={}
    for pol in variants:
        st=score_state(paths,features,baseline_emb,args,pol,
                       stable_seed(args.seed,item['id'],'control',pol))
        ix=int(np.argmax(st['q']))
        selected[pol]=dict(index=ix,answer=paths[ix]['answer'],
                           optimized_weight=float(st['q'][ix]),energy=st['energy'])
        state_dict[pol]=dict(q=st['q'].tolist(),unary=st['unary'].tolist())
    final_policy=selected[args.search_policy] if args.search_policy in selected else None
    if final_policy is None:
        st=score_state(paths,features,baseline_emb,args,args.search_policy)
        ix=int(np.argmax(st['q']))
        final_policy=dict(index=ix,answer=paths[ix]['answer'],
                          optimized_weight=float(st['q'][ix]),energy=st['energy'])
        selected[args.search_policy]=final_policy
    # Reference controls use only initial independent samples. Vote and score
    # are computed without gold; direction samples included in this baseline.
    initial_vote=choose_vote(initial_snapshot,greedy['answer'])
    selected['initial_vote']=dict(answer=initial_vote)
    selected['greedy']=dict(answer=greedy['answer'])
    selected['all_vote']=dict(answer=choose_vote(paths,greedy['answer']))
    # Generated output-token budget of search (includes initial and revisions,
    # excludes matched control). Independent-sample control consumes at least
    # as many generated output tokens. Its scoring compute is much cheaper.
    current=vars(lm.usage).copy()
    search_usage=usage_delta(current,checkpoint)
    matched_samples=[];matched_tokens=0
    if args.matched_control:
        target=search_usage['generated_tokens']
        for ix in range(args.max_matched_samples):
            if matched_tokens>=target:break
            pre=lm.usage.generated_tokens
            p=path_from_sample(lm,item,stable_seed(args.seed,item['id'],'matched',ix),
                               args.max_new_tokens,'matched',root=f'matched_{ix}')
            matched_tokens+=lm.usage.generated_tokens-pre
            if p is not None:matched_samples.append(p)
        selected['matched_vote']=dict(answer=choose_vote(matched_samples,greedy['answer']))
        selected['matched_count']=dict(answer=len(matched_samples))
    final_directions=score_state(paths,features,baseline_emb,args,'full')['direction_raw']
    for i,(p,f) in enumerate(zip(paths,features)):
        p.update(path_logp=f['path_logp'],answer_logp=f['answer_logp'],
                 question_contrast=f['question_contrast'],
                 direction_raw=float(final_directions[i]))
    out=dict(id=item['id'],domain=item.get('domain','unknown'),question=item['question'],
             options=item.get('options'),gold=item.get('answer'),
             selected=selected,paths=paths,search_policy=args.search_policy,
             iterations=history,initial_population=len(initial_snapshot),
             final_population=len(paths),generated_revisions=expanded,
             guide_count=sum(p['origin']=='guide' for p in paths),
             state_weights=state_dict,search_usage=search_usage,
             matched_usage=usage_delta(vars(lm.usage),current),
             matched_target_met=(not args.matched_control or matched_tokens>=search_usage['generated_tokens']),
             matched_samples=[dict(answer=p['answer'],source=p['source'],
                                   text=p['trajectory']) for p in matched_samples],
             elapsed_s=time.monotonic()-start)
    # EVALUATION ONLY: no truth information used in any candidate expansion or
    # ranking. For free-form items with no gold, 'correctness' is null.
    gold=item.get('answer')
    out['correctness']={name:(None if gold is None else
                               normalize_answer(value['answer'])==normalize_answer(gold))
                        for name,value in selected.items() if name!='matched_count'}
    out['oracle_any_correct']=(None if gold is None else any(
        normalize_answer(p['answer'])==normalize_answer(gold) for p in paths))
    return out


class FrozenWithEmbeddings(core.QwenFrozen):
    """Expose question/answer representation with no additional training."""
    def embed_text(self,text):
        torch=self.torch
        ids=self.tok(text,return_tensors='pt',add_special_tokens=False).input_ids.to(self.device)
        # Limit embedding prefill; last 96 hidden states are averaged, not
        # model weights. Do not perform embedding operations with gradients.
        ids=ids[:,-max(16,128):]
        with torch.inference_mode():
            if hasattr(self.net,'model'):
                hidden=self.net.model(input_ids=ids,use_cache=False).last_hidden_state
            else:
                hidden=self.net(input_ids=ids,use_cache=False,output_hidden_states=True).hidden_states[-1]
            vec=hidden[0,-min(96,hidden.size(1)):,:].float().mean(dim=0)
            vec=torch.nn.functional.normalize(vec,dim=0)
        self.usage.score_calls+=1;self.usage.score_tokens+=int(ids.shape[1])
        return vec.cpu().numpy()


class MockLM:
    """Deterministic offline contract test, NOT empirical model accuracy."""
    def __init__(self):
        self.usage=core.Usage();self.i=0
    def generate(self,prompt,seed,max_new_tokens,greedy,stop_on_line=False):
        self.i+=1;self.usage.generation_calls+=1
        self.usage.generated_tokens+=15
        if 'Revised reasoning:' in prompt:
            return 'Check the original requirement again.\nFinal answer: C'
        return ('One plausible calculation.\nFinal answer: A' if greedy or self.i%2 else
                'An alternative calculation.\nFinal answer: B')
    def choice_probs(self,prompt):
        self.usage.score_calls+=1;return dict(A=.4,B=.3,C=.2,D=.1)
    def logprob(self,prompt,continuation):
        self.usage.score_calls+=1
        # No reference/gold used. Contract test for finite scoring.
        return -0.8+0.01*len(continuation.split())-0.2*('[question withheld]' in prompt)
    def embed_text(self,text):
        self.usage.score_calls+=1
        h=hashlib.sha256(text.encode()).digest()
        return norm(np.frombuffer(h[:24],dtype=np.uint8).astype(float)-127.)


def self_test():
    assert parse_answer('Interest = 675\nSo the answer is - C.',core.BUILTIN[0])==('C','explicit')
    assert parse_answer('Calculated total.\nFinal answer: (D)',core.BUILTIN[0])==('D','explicit')
    assert parse_answer('Total = 975\nFinal answer: 975',core.BUILTIN[0])==('C','explicit_option_text')
    assert parse_answer('Total = 1125\nFinal answer: $1,125',core.BUILTIN[0])==('D','explicit_option_text')
    assert parse_answer('Step\nFinal answer: 975',{'question':'test'})==('975','explicit')
    assert parse_answer('Claim\nResult',{'question':'test'})==('Result','last_line')
    assert normalize_answer('  foo. ')=='foo'
    assert cosine([1,0],[1,0])==1.
    assert cosine([1,0],[0,1])==0.
    x=dict(core.BUILTIN[0]);x['answer']='A'
    assert question_prompt(x)==question_prompt(core.BUILTIN[0])
    assert withheld_prompt(x)==withheld_prompt(core.BUILTIN[0])
    a=argparse.Namespace(seed=3,guides=3,initial=2,rounds=2,expansions=2,
        max_new_tokens=40,answer_weight=1.,likelihood_weight=.25,
        question_weight=.7,direction_weight=.6,kappa=.55,temperature=.8,
        search_policy='full',matched_control=True,max_matched_samples=30)
    mock=MockLM();out=run_problem(mock,core.BUILTIN[0],a)
    altered=dict(core.BUILTIN[0]);altered['answer']='D'  # gold must never affect inference
    altered_result=run_problem(MockLM(),altered,a)
    assert [p['trajectory'] for p in altered_result['paths']]==[p['trajectory'] for p in out['paths']]
    assert {k:v['answer'] for k,v in altered_result['selected'].items()}=={k:v['answer'] for k,v in out['selected'].items()}
    assert out['final_population']>=out['initial_population']
    assert out['generated_revisions']==4
    assert any(p['origin']=='refined' and p['answer']=='C' for p in out['paths'])
    assert 'full' in out['selected'] and 'no_nonlocal' in out['selected']
    assert out['matched_usage']['generated_tokens']>=out['search_usage']['generated_tokens']
    assert out['matched_target_met']
    assert set(out['correctness'].values()) <= {True,False}
    free={'id':'open','question':'Why is the sky blue?'}
    out2=run_problem(MockLM(),free,a)
    assert out2['correctness']['full'] is None and out2['oracle_any_correct'] is None
    assert out2['final_population']>=1
    print('SELF-TEST PASSED: generic parsing; gold exclusion; iterative revision; '
          'simplex energy; ablations; matched-token control; open-ended input. '
          'Mock tests DO NOT establish answer accuracy.')


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--model',default='Qwen/Qwen2.5-1.5B')
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--input',default='',help='JSON or JSONL list with question; options and answer optional')
    parser.add_argument('--questions',type=int,default=2,help='0 means all problems')
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--domains',default='')
    parser.add_argument('--guides',type=int,default=4)
    parser.add_argument('--initial',type=int,default=4)
    parser.add_argument('--rounds',type=int,default=2)
    parser.add_argument('--expansions',type=int,default=2)
    parser.add_argument('--max-new-tokens',type=int,default=128)
    parser.add_argument('--answer-weight',type=float,default=1.)
    parser.add_argument('--likelihood-weight',type=float,default=.25)
    parser.add_argument('--question-weight',type=float,default=.75)
    parser.add_argument('--direction-weight',type=float,default=.65)
    parser.add_argument('--kappa',type=float,default=.55)
    parser.add_argument('--temperature',type=float,default=.8)
    parser.add_argument('--search-policy',choices=['full','answer_only','no_question','no_direction','no_nonlocal'],default='full')
    parser.add_argument('--matched-control',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--max-matched-samples',type=int,default=40)
    parser.add_argument('--seed',type=int,default=20261123)
    parser.add_argument('--show-paths',action='store_true')
    parser.add_argument('--output',default='qwen_iterative_question_nonlocal_results.json')
    args=parser.parse_args()
    if args.self_test:self_test();return
    if any(getattr(args,n)<0 for n in ['questions','guides','initial','rounds','expansions']) or args.max_new_tokens<12:
        parser.error('counts must be nonnegative and max-new-tokens >= 12')
    if args.temperature<=0 or args.max_matched_samples<1:
        parser.error('temperature > 0 and max-matched-samples >= 1 required')
    rows=core.read_items(args)
    if not rows:raise SystemExit('No selected questions')
    lm=FrozenWithEmbeddings(args.model,args.device,args.threads)
    results=[];t=time.monotonic()
    for i,item in enumerate(rows,1):
        print(f'\n[{i}/{len(rows)}] {item["domain"]}: {item["question"][:110]}',flush=True)
        row=run_problem(lm,item,args)
        results.append(row)
        print(f'  paths {row["initial_population"]} -> {row["final_population"]}; '
              f'guide={row["guide_count"]}; revisions={row["generated_revisions"]}; '
              f'oracle_POST_HOC={row["oracle_any_correct"]}',flush=True)
        for k in ['greedy','initial_vote','full','answer_only','no_question',
                  'no_direction','no_nonlocal','shuffled_question',
                  'shuffled_graph','matched_vote']:
            if k not in row['selected']:continue
            v=row['selected'][k]
            correctness=row['correctness'].get(k)
            verdict=('CORRECT' if correctness is True else 'wrong' if correctness is False else 'unscored')
            print(f'  {k:21s} {str(v["answer"])[:65]:65s} {verdict}',flush=True)
        if args.show_paths:
            for ix,p in enumerate(row['paths']):
                cor=None if row['gold'] is None else normalize_answer(p['answer'])==normalize_answer(row['gold'])
                print(f'    PATH {ix+1:02d} {p["origin"]:8s} ans={str(p["answer"])[:25]} '
                      f'Qcontrast={p["question_contrast"]:+.3f} '
                      f'direction={p["direction_raw"]:+.3f} gold_POST_HOC={cor}')
                print('      '+p['trajectory'][:190].replace('\n',' / '))
            for r in row['iterations']:
                print(f'    round {r["round"]}: '+str(r['selections']))
        Path(args.output).write_text(json.dumps(dict(config=vars(args),model=args.model,
              results=results,usage=vars(lm.usage),elapsed_s=time.monotonic()-t),indent=2))
        print('  saved',args.output,flush=True)
    graded=[r for r in results if r['gold'] is not None]
    if graded:
        print('\n==== ACCURACY (NOT statistically meaningful for tiny N) ====')
        for k in ['greedy','initial_vote','full','answer_only','no_question','no_direction',
                  'no_nonlocal','shuffled_question','shuffled_graph','matched_vote']:
            applicable=[r for r in graded if k in r['correctness']]
            if applicable:
                count=sum(r['correctness'][k] for r in applicable)
                print(f'{k:21s} {count}/{len(applicable)}')
    print('\nCompute:',vars(lm.usage),'elapsed_s:',round(time.monotonic()-t,1))
    print('NOTE: question contrast, direction and nonlocal scores are heuristics, not truth. '
          'The matched baseline matches generated OUTPUT TOKENS only, not total FLOPs.')

if __name__=='__main__':main()
