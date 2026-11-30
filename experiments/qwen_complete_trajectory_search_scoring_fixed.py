#!/usr/bin/env python3
"""Frozen Qwen: cross-domain COMPLETE reasoning-trajectory search and ranking.

Scientific purpose
------------------
At each question, sample alternative FIRST reasoning steps, force independent
continuations from each, and rank the COMPLETED trajectories. This differs
from greedy local-step selection. Model weights are FROZEN.

Output reports (1) the accuracy of the selected trajectory and (2) an
EVALUATION-ONLY oracle: whether *any* sampled trajectory answered correctly.
The gold answer is NEVER passed to the model or used for selection.

Policies (all use precisely the same generated trajectory pool):
  model_best     : select the complete trajectory with highest normalized LM logp
  answer_conf    : select the trajectory with highest model option confidence
  joint_best     : select with both model likelihood and answer confidence
  vote           : majority of generated final answers; ties -> joint_best
  collective     : DFT-inspired free energy over completed trajectories
  spectral       : collective free energy plus graph-Fourier smoothness
  shuffled_graph : graph-edge shuffle negative control for collective method

Interaction edges are only textual/answer agreement and shared-origin proxy;
not a theorem about entailment, not a truth verifier, and not an established
physical density functional. The lowest free energy need NOT be correct.

Example:
  python qwen_complete_trajectory_search.py --self-test
  python qwen_complete_trajectory_search.py --model Qwen/Qwen2.5-1.5B \
      --questions 2 --branches 3 --completions 2 --show-paths
  python qwen_complete_trajectory_search.py --model Qwen/Qwen2.5-1.5B \
      --questions 6 --branches 3 --completions 2 \
      --output qwen_trajectory_results_6.json

Can also accept a JSON/JSONL file with items:
 {"id":"example", "domain":"logic", "question":"...",
  "options":{"A":"...","B":"...","C":"...","D":"..."}, "answer":"B"}
For open-ended questions, omit options/answer. They will be saved but not
assigned automatic correctness. All six built-in examples are multiple-choice.

Requires torch, transformers, numpy. Tested code mechanics without checkpoint;
actual Qwen GPU measurements must be run by the user.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BUILTIN = [
    {"id":"brenda", "domain":"math",
     "question":"Brenda invests $300 at simple interest equal to three-quarters of the original amount per year. How much does she have in total after 3 years?",
     "options":{"A":"$525", "B":"$675", "C":"$975", "D":"$1,125"}, "answer":"C"},
    {"id":"logic", "domain":"logic",
     "question":"All members of Club R are artists. No artists are licensed pilots. Which conclusion must follow?",
     "options":{"A":"Some members of Club R are licensed pilots.","B":"No members of Club R are licensed pilots.",
                "C":"All licensed pilots are members of Club R.","D":"No one belongs to Club R."},"answer":"B"},
    {"id":"factual", "domain":"grounded_factual",
     "question":"Use only this notice: 'The archive is open Tuesday to Friday from 10:00 to 16:00, and Saturday from 11:00 to 14:00. It is closed Sunday and Monday.' A visitor arrives on Monday at 12:00. Can the visitor enter?",
     "options":{"A":"Yes, because it is noon.","B":"Yes, until 14:00.","C":"Only with a student card.","D":"No, it is closed on Mondays."},"answer":"D"},
    {"id":"planning", "domain":"planning",
     "question":"A product must be tested before it can be packaged, packaged before it can be labelled, and labelled before it can be shipped. Testing is complete; nothing else has been done. Which operation can happen next?",
     "options":{"A":"Package the product.","B":"Ship the product.","C":"Label the product.","D":"Skip directly to shipping."},"answer":"A"},
    {"id":"code", "domain":"code",
     "question":"In Python, what is printed?\nitems = [1, 2]\nother = items\nother.append(3)\nprint(len(items))",
     "options":{"A":"1","B":"2","C":"3","D":"An exception"},"answer":"C"},
    {"id":"science", "domain":"science",
     "question":"An ideal gas is in a rigid sealed container with a constant amount of gas. Its absolute temperature in kelvin doubles. What happens to its pressure?",
     "options":{"A":"It becomes half as large.","B":"It doubles.","C":"It stays the same.","D":"It becomes four times as large."},"answer":"B"},
    {"id":"commonsense", "domain":"commonsense",
     "question":"It has been raining heavily for an hour. A cyclist sees a shiny wet road and must brake. Which is the most sensible precaution?",
     "options":{"A":"Brake earlier and more gently because traction may be reduced.","B":"Brake later because the tires grip wet roads better.","C":"Close both eyes while braking.","D":"Remove the bicycle tires before braking."},"answer":"A"},
]


def stable_seed(*parts):
    data='|'.join(map(str,parts)).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:4],'little') % (2**31)


def validate_item(x):
    if not isinstance(x,dict) or not isinstance(x.get('question'),str) or not x['question'].strip():
        raise ValueError('Each item needs a nonempty question')
    if 'options' in x:
        if not isinstance(x['options'],dict) or set(x['options'])!=set('ABCD'):
            raise ValueError('Multiple-choice options must be keys A,B,C,D')
        if 'answer' in x and str(x['answer']).upper() not in set('ABCD'):
            raise ValueError('Gold answer must be A, B, C or D')
    return x


def base_prompt(item):
    # Do not include any gold, here or in other inference prompts.
    p='Question: '+item['question'].strip()+'\n'
    if 'options' in item:
        p+='Options:\n'+''.join(f'{k}) {item["options"][k]}\n' for k in 'ABCD')
    return p+'\nReasoning:\n'


def clean_generation(text):
    """Discard base-model continuations into a different exercise."""
    return re.split(r'(?im)^\s*(?:Question|Problem)\s*:',text,maxsplit=1)[0].strip()


def first_line(text):
    t=clean_generation(text).split('\n')[0].strip()
    t=re.sub(r'^\s*(?:[-*]\s+|Step\s*\d+\s*[:.\-)]+|\d+[.)]\s*)','',t,flags=re.I)
    return t[:320].strip()


def extracted_choice(text):
    t=clean_generation(text)
    # Prefer last explicitly marked final answer; reject bare numbers in prose.
    choices=re.findall(r'(?im)^\s*(?:Final\s+answer|Answer)\s*:\s*(?:option\s*)?([A-D])\b',t)
    if choices:return choices[-1].upper()
    choices=re.findall(r'(?im)\b(?:the\s+)?(?:correct\s+)?answer\s+is\s+(?:option\s*)?([A-D])\b',t)
    if choices:return choices[-1].upper()
    choices=re.findall(r'(?im)\b(?:the\s+)?correct\s+option\s+is\s+(?:option\s*)?([A-D])\b',t)
    if choices:return choices[-1].upper()
    # Numeric option declaration (e.g. 'A) $525'), without treating
    # arbitrary reasoning bullets like 'B) Ship the product' as final answers.
    lines=[line.strip() for line in t.splitlines() if line.strip()]
    if lines:
        m=re.fullmatch(r'([A-D])[).:]\s*\$?\s*[-+]?\d+(?:[,.]\d+)*\s*',lines[-1],flags=re.I)
        if m:return m.group(1).upper()
    return None


def trim_after_answer(text):
    text=clean_generation(text)
    pattern=r'(?im)^\s*(?:Final\s+answer|Answer)\s*:\s*(?:option\s*)?[A-D]\b[^\n]*'
    m=re.search(pattern,text)
    if m:return text[:m.end()].strip()
    return text


def strip_answer_for_confidence(text):
    """Remove explicit option declarations from the reasoning before scoring.

    This is *not* a truth verifier. It prevents a trivial copying shortcut:
    asking how likely an option is immediately after the text says that option.
    Standard final-answer labels, 'The answer is A', and standalone 'A) $525'
    all need removal. The intermediate reasoning remains intact.
    """
    t=clean_generation(text)
    # Remove full lines giving an explicit lettered conclusion.
    t=re.sub(r'(?im)^\s*(?:(?:the\s+)?(?:correct\s+)?answer\s*(?::|is)|'
             r'final\s+(?:answer|option)\s*(?::|is)|'
             r'(?:the\s+)?correct\s+option\s+is)\s*(?:option\s*)?[A-D]\b[^\n]*$',
             '',t)
    # Remove option-label-only final lines, e.g., 'A) $525' or 'B'.
    t=re.sub(r'(?im)^\s*[A-D]\s*[).:]\s*[^\n]*$', '', t)
    t=re.sub(r'(?im)^\s*[A-D]\s*$', '', t)
    # Eliminate any inline conclusions that remain inside a longer line.
    t=re.sub(r'(?i)\b(?:the\s+)?(?:correct\s+)?answer\s+is\s+(?:option\s*)?[A-D]\b\.?', '',t)
    t=re.sub(r'(?i)\b(?:the\s+)?correct\s+option\s+is\s+[A-D]\b\.?', '',t)
    return t.strip()


def tokenize_content(s):
    # Normalize numbers and token strings; content similarity != logical support.
    words=re.findall(r'[a-z]+|\d+(?:\.\d+)?',s.lower())
    stop={'the','a','an','is','are','and','or','to','of','in','this','that','answer',
          'option','correct','it','so','from','for','with','will','be','has','have'}
    return set(w for w in words if w not in stop)


def cosine_jaccard(a,b):
    x=tokenize_content(a);y=tokenize_content(b)
    if not x and not y:return 1.0
    return len(x&y)/max(1,len(x|y))


def score_z(v):
    a=np.asarray(v,float)
    sd=float(a.std())
    return (a-a.mean())/sd if sd>1e-9 else np.zeros_like(a)


def softmax(x):
    x=np.asarray(x,float)
    ex=np.exp(np.clip(x-np.max(x),-80,0))
    return ex/ex.sum()


@dataclass
class Usage:
    generation_calls:int=0
    generated_tokens:int=0
    score_calls:int=0
    score_tokens:int=0


class QwenFrozen:
    def __init__(self,name,device,threads):
        import torch
        from transformers import AutoTokenizer,AutoModelForCausalLM
        torch.set_num_threads(threads)
        device=('cuda' if torch.cuda.is_available() else 'cpu') if device=='auto' else device
        if device=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but not available')
        self.torch=torch;self.device=device
        print(f'Loading FROZEN {name} on {device}...',flush=True)
        self.tok=AutoTokenizer.from_pretrained(name)
        self.net=AutoModelForCausalLM.from_pretrained(name,dtype=torch.float16 if device=='cuda' else torch.float32).to(device).eval()
        for p in self.net.parameters():p.requires_grad_(False)
        self.usage=Usage();self.cache={}

    def generate(self,prompt,seed,max_new_tokens,greedy,stop_on_line=False):
        torch=self.torch;tok=self.tok
        ids=tok(prompt,return_tensors='pt',add_special_tokens=False).input_ids.to(self.device)
        start=ids.shape[-1]
        from transformers import StoppingCriteria,StoppingCriteriaList
        class NewlineStop(StoppingCriteria):
            def __call__(self,input_ids,scores,**kwargs):
                return input_ids.shape[-1]-start>=2 and '\n' in tok.decode(input_ids[0,start:],skip_special_tokens=True)
        stopper=StoppingCriteriaList([NewlineStop()]) if stop_on_line else None
        torch.manual_seed(int(seed))
        if self.device=='cuda':torch.cuda.manual_seed_all(int(seed))
        kwargs=dict(max_new_tokens=max_new_tokens,do_sample=not greedy,pad_token_id=tok.eos_token_id,
                    eos_token_id=tok.eos_token_id,use_cache=True)
        if not greedy:kwargs.update(temperature=0.85,top_p=0.95)
        if stopper is not None:kwargs['stopping_criteria']=stopper
        with torch.inference_mode():out=self.net.generate(ids,**kwargs)
        suffix=out[0,start:]
        self.usage.generation_calls+=1
        self.usage.generated_tokens+=int(suffix.numel())
        return tok.decode(suffix,skip_special_tokens=True)

    def logprob(self,prompt,continuation):
        """Mean token log likelihood of FULL continued trajectory."""
        key=(prompt,continuation)
        if key in self.cache:return self.cache[key]
        aa=self.tok.encode(prompt,add_special_tokens=False)
        bb=self.tok.encode(continuation,add_special_tokens=False)
        if not aa or not bb:return -100.0
        torch=self.torch
        ids=torch.tensor([aa+bb],dtype=torch.long,device=self.device)
        with torch.inference_mode():
            if hasattr(self.net,'model') and hasattr(self.net,'lm_head'):
                hidden=self.net.model(input_ids=ids,use_cache=False).last_hidden_state
                logits=self.net.lm_head(hidden[0,len(aa)-1:len(aa)+len(bb)-1]).float()
            else:
                logits=self.net(input_ids=ids,use_cache=False).logits[0,len(aa)-1:-1].float()
            targets=torch.tensor(bb,device=self.device,dtype=torch.long)
            selected=torch.log_softmax(logits,dim=-1).gather(-1,targets[:,None]).squeeze(-1)
            score=float(selected.mean().item())
        self.usage.score_calls+=1;self.usage.score_tokens+=len(aa)+len(bb)
        if len(self.cache)<25000:self.cache[key]=score
        return score

    def choice_probs(self,prompt):
        """Four-way probabilities using one model forward (single-token choices).

        It scores the actual next-token continuation (not label correctness).
        """
        ids_by_choice=[self.tok.encode(k,add_special_tokens=False) for k in 'ABCD']
        if any(len(ids)!=1 for ids in ids_by_choice):
            # Slow fallback if this tokenizer maps an option to multiple tokens.
            ls=np.array([self.logprob(prompt,k) for k in 'ABCD'],float)
            return {k:float(p) for k,p in zip('ABCD',softmax(ls))}
        encoded=self.tok(prompt,return_tensors='pt',add_special_tokens=False).input_ids.to(self.device)
        torch=self.torch
        with torch.inference_mode():
            if hasattr(self.net,'model') and hasattr(self.net,'lm_head'):
                h=self.net.model(input_ids=encoded,use_cache=False).last_hidden_state
                logits=self.net.lm_head(h[:,-1,:]).float()[0]
            else:logits=self.net(input_ids=encoded,use_cache=False).logits[0,-1].float()
            chosen=torch.stack([logits[ids[0]] for ids in ids_by_choice])
            probs=torch.softmax(chosen,dim=0).detach().cpu().numpy()
        self.usage.score_calls+=1;self.usage.score_tokens+=int(encoded.shape[-1])
        return {k:float(p) for k,p in zip('ABCD',probs)}


def make_first_steps(lm,item,args):
    p=base_prompt(item)
    steps=[];seen=set()
    for i in range(args.branches*2):
        if len(steps)>=args.branches:break
        raw=lm.generate(p,stable_seed(args.seed,item['id'],'first',i),args.step_tokens,
                        greedy=(i==0),stop_on_line=True)
        s=first_line(raw)
        if not s or s.casefold() in seen:continue
        seen.add(s.casefold());steps.append(s)
    return steps


def make_trajectory(lm,item,step,branch_index,continuation_index,args):
    p=base_prompt(item)
    # Stop at a first explicit final answer if it occurs in the complete sample.
    raw=lm.generate(p+step+'\n',stable_seed(args.seed,item['id'],'completion',branch_index,continuation_index),
                    args.completion_tokens,greedy=(continuation_index==0),stop_on_line=False)
    completion=trim_after_answer(raw)
    text=step+'\n'+completion if completion else step
    if 'options' in item:
        choice=extracted_choice(completion) or extracted_choice(step)
        answer_prefix=p+strip_answer_for_confidence(text)+'\nFinal answer: '
        probs=lm.choice_probs(answer_prefix)
        source='explicit' if choice else 'logit_fallback'
        if not choice:choice=max('ABCD',key=lambda k:probs[k])
        answer_conf=float(probs[choice])
    else:
        choice=text[:800];probs=None;source='open_ended';answer_conf=None
    lp=lm.logprob(p,text)
    return dict(branch=branch_index+1,completion_index=continuation_index+1,
                first_step=step,continuation=completion,trajectory=text,
                prediction=choice,answer_source=source,answer_probs=probs,
                answer_confidence=answer_conf,path_mean_logp=lp)


def branch_pool(lm,item,args):
    steps=make_first_steps(lm,item,args)
    paths=[];seen=set()
    for i,first in enumerate(steps):
        for k in range(args.completions):
            p=make_trajectory(lm,item,first,i,k,args)
            # Avoid counting IDENTICAL reasoning twice as independent evidence.
            key=(p['trajectory'].strip().casefold(),p['prediction'])
            if key in seen:continue
            seen.add(key);paths.append(p)
    return steps,paths


def path_features(paths):
    # Joint score: objective fixed before looking at gold. Z-scoring prevents
    # log-likelihood scale from trivially dominating answer confidence.
    raw=np.array([p['path_mean_logp'] for p in paths],float)
    for p in paths:
        if p['answer_confidence'] is None:
            p['answer_confidence']=1.0
    conf=np.array([math.log(max(1e-9,p['answer_confidence'])) for p in paths],float)
    b=score_z(raw)+0.35*score_z(conf)
    return raw,conf,b


def interaction_graph(paths):
    n=len(paths);j=np.zeros((n,n))
    for i in range(n):
        for k in range(i+1,n):
            a=paths[i];b=paths[k]
            sim=cosine_jaccard(a['trajectory'],b['trajectory'])
            same=a['prediction']==b['prediction']
            origin=a['branch']==b['branch']
            # Substantial penalties for disagreement, small bonus if paths
            # truly share textual content; this is NOT semantic verification.
            value=(0.75 if same else -0.65)*sim+(0.20 if origin else 0.0)
            j[i,k]=j[k,i]=float(np.clip(value,-1,1))
    return j


def graph_laplacian(j):
    w=np.maximum(np.asarray(j,float),0)
    np.fill_diagonal(w,0.)
    return np.diag(w.sum(axis=1))-w


def free_energy(q,b,j,t,kappa,tau,spectral):
    q=np.asarray(q,float)
    entropy=float(np.dot(q,np.log(np.clip(q,1e-15,1))))
    val=float(-b@q+t*entropy-0.5*kappa*q@j@q)
    if tau:
        val+=0.5*tau*float(q@spectral@q)
    return val


def minimize_energy(b,j,temp=0.8,kappa=0.65,tau=0.0,seed=0):
    """Numerically minimize proposed simplex free energy with multi-start and
    monotone line search. Spectral penalty g(lambda)=lambda**2/(1+lambda).

    Nonconvex F can have different local minima; this is not a certified global
    minimum. Report the attained energy, not a proof of global optimality.
    """
    b=np.asarray(b,float);j=np.asarray(j,float);n=len(b)
    lap=graph_laplacian(j)
    eig,u=np.linalg.eigh(lap)
    filt=eig**2/(1+eig) # genuine frequency-dependent penalty, not a renaming
    spectral=(u*filt)@u.T
    rng=np.random.default_rng(seed)
    starts=[np.ones(n)/n,softmax(b/temp)]
    for ix in range(min(n,6)):
        q=np.ones(n)*1e-3;q[ix]=1-1e-3*(n-1);starts.append(q)
    starts.extend(rng.dirichlet(np.ones(n),size=2))
    best=None
    for initial in starts:
        q=np.asarray(initial,float).copy()
        energy=free_energy(q,b,j,temp,kappa,tau,spectral)
        for _ in range(180):
            # exp-gradient proposal is positive and simplex-constrained
            grad=-b+temp*(np.log(np.clip(q,1e-15,1))+1)-kappa*(j@q)+tau*(spectral@q)
            logits=np.log(np.clip(q,1e-15,1))-grad/temp
            proposal=softmax(logits)
            step=1.0
            improved=False
            for _ in range(18):
                qq=(1-step)*q+step*proposal
                en=free_energy(qq,b,j,temp,kappa,tau,spectral)
                if en < energy-1e-11:
                    improved=True;break
                step*=0.5
            if not improved:break
            if np.max(np.abs(qq-q))<1e-9:
                q=qq;energy=en;break
            q=qq;energy=en
        if best is None or energy<best[0]:best=(energy,q)
    return best[1],float(best[0]),eig.tolist()


def select_policies(paths,args):
    if not paths:return {},{}
    raw,conf,b=path_features(paths)
    j=interaction_graph(paths)
    model_idx=int(np.argmax(raw))
    conf_idx=int(np.argmax(conf))
    joint_idx=int(np.argmax(b))
    tally=Counter(p['prediction'] for p in paths)
    most=max(tally.values())
    winners={a for a,n in tally.items() if n==most}
    if len(winners)>1:vote_idx=joint_idx
    else:vote_idx=max([i for i,p in enumerate(paths) if p['prediction'] in winners],key=lambda i:b[i])
    q_coll,e_coll,eigs=minimize_energy(b,j,args.temperature,args.kappa,0.,stable_seed(args.seed,'collective'))
    q_spec,e_spec,eigs=minimize_energy(b,j,args.temperature,args.kappa,args.spectral_tau,stable_seed(args.seed,'spectral'))
    # Negative control: shuffle symmetric off-diagonal edge weights, preserving
    # their multiset but destroying the trajectory-to-edge mapping.
    n=len(paths);rng=np.random.default_rng(stable_seed(args.seed,'edge_shuffle'))
    ii=np.triu_indices(n,1);weights=j[ii].copy();rng.shuffle(weights)
    fake=np.zeros_like(j);fake[ii]=weights;fake[(ii[1],ii[0])]=weights
    q_shuff,e_shuff,_=minimize_energy(b,fake,args.temperature,args.kappa,0.,stable_seed(args.seed,'shuffled'))
    idx={'model_best':model_idx,'answer_conf':conf_idx,'joint_best':joint_idx,'vote':int(vote_idx),
         'collective':int(np.argmax(q_coll)),'spectral':int(np.argmax(q_spec)),
         'shuffled_graph':int(np.argmax(q_shuff))}
    diagnostics=dict(path_model_scores=raw.tolist(),path_confidence_scores=conf.tolist(),
                     path_joint_scores=b.tolist(),couplings=j.tolist(),
                     collective_q=q_coll.tolist(),spectral_q=q_spec.tolist(),
                     shuffled_q=q_shuff.tolist(),free_energies=dict(collective=e_coll,spectral=e_spec,shuffled=e_shuff),
                     spectral_eigenvalues=eigs,answer_vote_counts=dict(tally))
    return idx,diagnostics


def baselines(lm,item,args):
    p=base_prompt(item)
    raw=lm.generate(p,stable_seed(args.seed,item['id'],'baseline'),args.completion_tokens,
                    greedy=True,stop_on_line=False)
    body=trim_after_answer(raw)
    if 'options' in item:
        ans=extracted_choice(body)
        if ans is None:
            probs=lm.choice_probs(p+body+'\nFinal answer: ')
            ans=max('ABCD',key=lambda k:probs[k]);source='logit_fallback'
        else:source='explicit'
    else:ans=body[:800];source='open_ended'
    return dict(prediction=ans,text=body,source=source)


def extra_sampling(lm,item,args,baseline,n_extra):
    votes=[baseline['prediction']];samples=[]
    p=base_prompt(item)
    for ix in range(n_extra):
        raw=lm.generate(p,stable_seed(args.seed,item['id'],'vote',ix),args.completion_tokens,
                        greedy=False,stop_on_line=False)
        t=trim_after_answer(raw)
        ans=extracted_choice(t) if 'options' in item else t[:800]
        if ans is None:
            probs=lm.choice_probs(p+t+'\nFinal answer: ')
            ans=max('ABCD',key=lambda k:probs[k])
        votes.append(ans)
        samples.append(dict(prediction=ans,text=t))
    freq=Counter(votes);mx=max(freq.values())
    winner=baseline['prediction'] if freq[baseline['prediction']]==mx else next(a for a in votes if freq[a]==mx)
    return dict(prediction=winner,counts=dict(freq),samples=samples)


def read_items(args):
    if args.input:
        path=Path(args.input)
        if path.suffix.lower()=='.jsonl':
            rows=[json.loads(s) for s in path.read_text().splitlines() if s.strip()]
        else:
            root=json.loads(path.read_text());rows=root if isinstance(root,list) else root['problems']
    else:rows=list(BUILTIN)
    for i,x in enumerate(rows):
        validate_item(x);x.setdefault('id',f'item_{i+1}');x.setdefault('domain','unknown')
    if args.domains:
        selected=set(args.domains.split(','));rows=[x for x in rows if x['domain'] in selected]
    return rows[args.start: args.start+args.questions] if args.questions else rows[args.start:]


def evaluate(gold,pred):
    return None if gold is None else bool(str(gold).casefold()==str(pred).casefold())


def self_test():
    assert len({x['domain'] for x in BUILTIN})>=6
    assert all(validate_item(x) for x in BUILTIN)
    assert '"answer"' not in base_prompt(BUILTIN[0])
    assert extracted_choice('A) wrong\nFinal answer: C\nQuestion: other')=='C'
    assert extracted_choice('It follows that the correct answer is B.')=='B'
    assert extracted_choice('B) blah') is None
    assert extracted_choice('The answer is A.') == 'A'
    assert extracted_choice('Step calculation\nA) $525') == 'A'
    assert trim_after_answer('Step\nFinal answer: A\nQuestion: irrelevant')=='Step\nFinal answer: A'
    assert first_line('Step 1: calculate first.\nStep 2')=='calculate first.'
    assert 'Final answer:' not in strip_answer_for_confidence('check calculation\nFinal answer: B')
    assert 'The answer is A' not in strip_answer_for_confidence('I = 225\nThe answer is A.')
    assert 'A) $525' not in strip_answer_for_confidence('I = 225\nA) $525')
    assert strip_answer_for_confidence('I = 225\nA) $525') == 'I = 225'
    paths=[dict(branch=1,prediction='A',trajectory='A valid common claim',path_mean_logp=-0.5,answer_confidence=.7),
           dict(branch=2,prediction='B',trajectory='B different claim',path_mean_logp=-2.,answer_confidence=.2),
           dict(branch=2,prediction='A',trajectory='A valid different claim',path_mean_logp=-1.,answer_confidence=.6)]
    class A:pass
    a=A();a.seed=12;a.temperature=.8;a.kappa=.65;a.spectral_tau=.6
    policies,diag=select_policies(paths,a)
    assert policies['model_best']==0
    assert sum(p['prediction']=='A' for p in paths)==2
    assert set(policies)=={'model_best','answer_conf','joint_best','vote','collective','spectral','shuffled_graph'}
    for key in ('collective_q','spectral_q','shuffled_q'):
        assert all(v>=0 for v in diag[key]) and abs(sum(diag[key])-1)<1e-9
    # Mathematical energy should be finite and the optimizer should never
    # return higher energy than its own uniform starting point.
    _,_,b=path_features(paths);j=interaction_graph(paths)
    q,e,eig=minimize_energy(b,j)
    assert math.isfinite(e) and len(eig)==3
    assert e<=free_energy(np.ones(3)/3,b,j,.8,.65,0,np.zeros((3,3)))+1e-7
    # No oracle/gold leaking into score/branch construction.
    item=dict(BUILTIN[0]);before=base_prompt(item)
    item['answer']='A';assert base_prompt(item)==before
    assert evaluate('C','C') is True and evaluate('C','A') is False
    print('SELF-TEST PASSED: prompts exclude gold; parser; complete-path scoring; '
          'energy decreases; Fourier spectral penalty; multi-domain; controls.')


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--model',default='Qwen/Qwen2.5-1.5B')
    ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--input',default='')
    ap.add_argument('--domains',default='')
    ap.add_argument('--questions',type=int,default=2,help='0 means all available')
    ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--branches',type=int,default=3)
    ap.add_argument('--completions',type=int,default=2,help='Continuations per distinct initial reasoning step')
    ap.add_argument('--step-tokens',type=int,default=64)
    ap.add_argument('--completion-tokens',type=int,default=144)
    ap.add_argument('--temperature',type=float,default=0.8)
    ap.add_argument('--kappa',type=float,default=0.65)
    ap.add_argument('--spectral-tau',type=float,default=0.6)
    ap.add_argument('--matched-extra',type=int,default=0,help='Extra full answers per question; 0 = same count as explored trajectories')
    ap.add_argument('--no-extra',action='store_true',help='Skip extra-answer generation control')
    ap.add_argument('--seed',type=int,default=20261122)
    ap.add_argument('--show-paths',action='store_true')
    ap.add_argument('--output',default='qwen_complete_trajectory_results.json')
    args=ap.parse_args()
    if args.self_test:self_test();return
    if args.questions<0 or args.branches<2 or args.completions<1 or args.completion_tokens<8:
        ap.error('questions>=0, branches>=2, completions>=1, completion_tokens>=8')
    if args.temperature<=0:ap.error('temperature must be positive')
    rows=read_items(args)
    if not rows:raise SystemExit('No selected questions')
    lm=QwenFrozen(args.model,args.device,args.threads)
    results=[];start=time.monotonic()
    modes=['baseline','model_best','answer_conf','joint_best','vote','collective','spectral','shuffled_graph','extra_sampling']
    for item_no,item in enumerate(rows,1):
        print(f'\n[{item_no}/{len(rows)}] {item["domain"]}: {item["question"][:135]}',flush=True)
        before=vars(lm.usage).copy()
        baseline=baselines(lm,item,args)
        first_steps,paths=branch_pool(lm,item,args)
        indices,diagnostics=select_policies(paths,args)
        policies={mode:dict(prediction=paths[ix]['prediction'],path_index=ix+1)
                  for mode,ix in indices.items()}
        policies['baseline']=baseline
        # Number of extra-sampling GENERATION CALLS is matched to the actual
        # tree's 1st-step generation plus continuation calls, approximately.
        tree_gen_calls=lm.usage.generation_calls-before['generation_calls']-1
        if not args.no_extra:
            n_extra=args.matched_extra if args.matched_extra else tree_gen_calls
            policies['extra_sampling']=extra_sampling(lm,item,args,baseline,n_extra)
        else:n_extra=0
        # Gold is accessed ONLY after ALL generation, scoring and selection.
        gold=item.get('answer')
        correctness={k:evaluate(gold,v['prediction']) for k,v in policies.items()}
        oracle=bool(any(evaluate(gold,p['prediction']) for p in paths)) if gold is not None else None
        oracle_explicit=bool(any(p['answer_source']=='explicit' and evaluate(gold,p['prediction']) for p in paths)) if gold is not None else None
        print(f'  baseline={baseline["prediction"]} | first steps={len(first_steps)}, complete paths={len(paths)}, oracle_any_correct={oracle}, oracle_explicit={oracle_explicit}',flush=True)
        for mode in modes:
            if mode not in policies:continue
            v=policies[mode]
            print(f'  {mode:15s} -> {str(v["prediction"]):7s} '
                  f'{"CORRECT" if correctness[mode] else ("wrong" if correctness[mode] is False else "unscored")}',flush=True)
        if args.show_paths:
            for i,p in enumerate(paths):
                is_correct=evaluate(gold,p['prediction'])
                print(f'    path {i+1}: branch={p["branch"]} cont={p["completion_index"]} '
                      f'answer={p["prediction"]} logp={p["path_mean_logp"]:+.3f} '
                      f'conf={p["answer_confidence"]:.3f} gold(post-hoc)={is_correct}')
                print('      '+p['trajectory'][:320].replace('\n',' / '))
            print('    path graph q_collective=',np.round(diagnostics['collective_q'],3).tolist())
            print('    path graph q_spectral=',np.round(diagnostics['spectral_q'],3).tolist())
        after=vars(lm.usage).copy()
        usage={k:after[k]-before[k] for k in before}
        result=dict(id=item['id'],domain=item['domain'],question=item['question'],
                    options=item.get('options'),gold=gold,baseline=baseline,
                    first_steps=first_steps,paths=paths,selected=policies,
                    correctness=correctness,oracle_any_correct=oracle,oracle_explicit_correct=oracle_explicit,
                    path_indices=indices,scoring=diagnostics,usage=usage,
                    extra_generation_calls=n_extra)
        results.append(result)
        Path(args.output).write_text(json.dumps(dict(model=args.model,config=vars(args),results=results,
                            total_usage=vars(lm.usage),elapsed_s=time.monotonic()-start),indent=2))
        print('  saved:',args.output,flush=True)
    evaluated=[r for r in results if r['gold'] is not None]
    print('\n========== COMPLETE-TRAJECTORY SEARCH ==========',flush=True)
    if evaluated:
        print(f'Oracle reachability (including logit-fallback choices) = {sum(r["oracle_any_correct"] for r in evaluated)}/{len(evaluated)}')
        print(f'Oracle explicitly generated correct answers = {sum(r["oracle_explicit_correct"] for r in evaluated)}/{len(evaluated)} '
              '(EVALUATION ONLY, not an inference strategy)')
        for mode in modes:
            checked=[r for r in evaluated if mode in r['selected']]
            if not checked:continue
            correct=sum(r['correctness'][mode] for r in checked)
            fixed=sum(r['correctness'][mode] and not r['correctness']['baseline'] for r in checked)
            damaged=sum(not r['correctness'][mode] and r['correctness']['baseline'] for r in checked)
            print(f'{mode:15s} {correct}/{len(checked)} ({100*correct/len(checked):.1f}%) '
                  f'wrong->right={fixed} right->wrong={damaged}')
    print('Total compute:',vars(lm.usage),'elapsed seconds:',round(time.monotonic()-start,1))
    print('WARNING: toy hand-authored questions; oracle uses gold ONLY after search. '
          'All graph interactions are heuristic and may reinforce wrong answers. '
          'A lower free energy is not proof of truth.')
    print('Saved:',str(Path(args.output).resolve()))

if __name__=='__main__':main()
