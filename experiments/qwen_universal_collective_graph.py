#!/usr/bin/env python3
"""Frozen-Qwen ONLINE reasoning graph across domains: exploratory ablation.

Unlike equation-graph solvers, this creates a graph of alternative NEXT STEPS
at every inference step, before committing to a step. No gold answer is shown
to the model. It runs the same machinery for math, logic, planning, evidence,
science, commonsense, and code multiple-choice questions.

Modes (identical step-generation budget per mode; different prefixes after
strategies diverge):
    likelihood -- select next step by frozen-model conditional log likelihood
    graph      -- local likelihood + past-step predictive couplings
    collective -- graph score + mean-field interactions among alternatives
    spectral   -- above + graph-Laplacian Fourier regularization

We measure *predictive co-occurrence*, NOT logical entailment or correctness.
Positive interactions do not imply truth. Spectral smoothing does not make
an inference more correct. Ablations are exploratory, not a novelty claim.

Example:
  python qwen_universal_collective_graph.py --self-test
  python qwen_universal_collective_graph.py \\
      --model Qwen/Qwen2.5-1.5B --questions 3 --steps 2 --branches 3 \\
      --modes likelihood,graph,collective,spectral --show-graph

Requires torch, transformers, numpy. GPU strongly recommended.
To supply your own problems, pass --input problems.jsonl. Two supported forms:
 multiple choice: {"id":"p1","domain":"logic","question":"...",
   "options":{"A":"...","B":"...","C":"...","D":"..."},"answer":"B"}
 open-ended: {"id":"p2","domain":"general","question":"Explain..."}
An open-ended item can include "answer" and "evaluation":"exact" for strict
normalized exact-match evaluation. Otherwise it is printed without an accuracy
claim. Gold/reference is used ONLY after every inference method has finished.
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

# A heterogeneous smoke-test, not an unseen/public benchmark. Grounded factual
# questions deliberately INCLUDE their evidence in the question.
BUILTIN = [
    {"id":"math_simple_interest", "domain":"math",
     "question":"Brenda invests $300 at simple interest equal to three-quarters of the original amount per year. How much does she have in total after 3 years?",
     "options":{"A":"$525", "B":"$675", "C":"$975", "D":"$1,125"},"answer":"C"},
    {"id":"logic_quantifiers", "domain":"logic",
     "question":"All members of Club R are artists. No artists are licensed pilots. Which conclusion must follow?",
     "options":{"A":"Some members of Club R are licensed pilots.",
                "B":"No members of Club R are licensed pilots.",
                "C":"All licensed pilots are members of Club R.",
                "D":"No one belongs to Club R."}, "answer":"B"},
    {"id":"grounded_library", "domain":"grounded_factual",
     "question":"Use only this notice: 'The archive is open Tuesday to Friday from 10:00 to 16:00, and Saturday from 11:00 to 14:00. It is closed Sunday and Monday.' A visitor arrives on Monday at 12:00. Can the visitor enter?",
     "options":{"A":"Yes, because it is noon.","B":"Yes, until 14:00.",
                "C":"Only with a student card.","D":"No, it is closed on Mondays."}, "answer":"D"},
    {"id":"planning_dependencies", "domain":"planning",
     "question":"A product must be tested before it can be packaged, packaged before it can be labelled, and labelled before it can be shipped. Testing is complete; nothing else has been done. Which operation can happen next?",
     "options":{"A":"Package the product.","B":"Ship the product.",
                "C":"Label the product.","D":"Skip directly to shipping."},"answer":"A"},
    {"id":"code_aliasing", "domain":"code",
     "question":"In Python, what is printed?\nitems = [1, 2]\nother = items\nother.append(3)\nprint(len(items))",
     "options":{"A":"1","B":"2","C":"3","D":"An exception"},"answer":"C"},
    {"id":"science_ideal_gas", "domain":"science",
     "question":"An ideal gas is in a rigid sealed container with a constant amount of gas. Its absolute temperature in kelvin doubles. What happens to its pressure?",
     "options":{"A":"It becomes half as large.","B":"It doubles.",
                "C":"It stays the same.","D":"It becomes four times as large."},"answer":"B"},
    {"id":"commonsense_wet_road", "domain":"commonsense",
     "question":"It has been raining heavily for an hour. A cyclist sees a shiny wet road and must brake. Which is the most sensible precaution?",
     "options":{"A":"Brake earlier and more gently because traction may be reduced.",
                "B":"Brake later because the tires grip wet roads better.",
                "C":"Close both eyes while braking.",
                "D":"Remove the bicycle tires before braking."},"answer":"A"},
    {"id":"math_age", "domain":"math",
     "question":"Charmaine will be 16 years old in 12 years. How old will she be 4 years from now?",
     "options":{"A":"24","B":"12","C":"4","D":"8"},"answer":"D"},
    {"id":"logic_existential", "domain":"logic",
     "question":"Every copper object conducts electricity. Some decorative objects are made of copper. Which conclusion is logically guaranteed?",
     "options":{"A":"All decorative objects conduct electricity.",
                "B":"No decorative objects conduct electricity.",
                "C":"Some decorative objects conduct electricity.",
                "D":"All conducting objects are decorative."},"answer":"C"},
    {"id":"grounded_rule", "domain":"grounded_factual",
     "question":"Use only these company rules: 'Access card T opens the laboratory, not the server room. Access card S opens the server room, not the laboratory. Employees with both cards can enter both.' Maya has only card T. Which statement is supported?",
     "options":{"A":"Maya can enter the laboratory but not the server room.",
                "B":"Maya can enter both rooms.","C":"Maya can enter only the server room.",
                "D":"Maya can enter neither room."},"answer":"A"},
    {"id":"planning_machine", "domain":"planning",
     "question":"A machine is unplugged. The safety rule is: inspect the cable before connecting power; connect power before running diagnostics; finish diagnostics before starting production. Which action is permitted first?",
     "options":{"A":"Start production.","B":"Inspect the cable.",
                "C":"Run diagnostics.","D":"Connect power without inspecting."},"answer":"B"},
    {"id":"code_loop", "domain":"code",
     "question":"What does this Python code print?\ntotal = 0\nfor i in range(3):\n    total += i\nprint(total)",
     "options":{"A":"6","B":"2","C":"0","D":"3"},"answer":"D"},
    {"id":"open_grounded_summary", "domain":"open_ended",
     "question":"An official notice states: 'The clinic accepts appointments from Tuesday to Friday only. Walk-ins are never accepted.' Can someone walk in on Wednesday without an appointment? Explain briefly."},
    {"id":"open_code_explanation", "domain":"open_ended",
     "question":"Explain the difference between copying a Python list with a[:] and assigning another name with b = a. Give a short example."},
]


def validate_item(item):
    if not isinstance(item, dict):
        raise ValueError('Each item must be a JSON object')
    if not isinstance(item.get('question'),str) or not item['question'].strip():
        raise ValueError('Missing non-empty question')
    if 'options' in item:
        if not isinstance(item['options'],dict) or set(item['options'])!=set('ABCD'):
            raise ValueError('Options must contain exactly A, B, C and D')
        if 'answer' in item and (len(str(item['answer']))!=1 or str(item['answer']).upper() not in 'ABCD'):
            raise ValueError('Multiple-choice answer must be A/B/C/D')
    else:
        if 'answer' in item and item.get('evaluation')!='exact':
            raise ValueError('For open-ended answers set evaluation="exact", or omit answer')
    return True


def has_choices(item):
    return 'options' in item


def stable_seed(*parts):
    b = '|'.join(map(str, parts)).encode('utf-8')
    return int.from_bytes(hashlib.sha256(b).digest()[:4], 'little') % (2**31)


def task_prefix(item):
    # Intentionally NEVER accesses item['answer'].
    if has_choices(item):
        options = '\n'.join(f'{k}) {item["options"][k]}' for k in 'ABCD')
        return f'Question: {item["question"]}\nOptions:\n{options}\n\nReasoning:\n'
    return f'Question: {item["question"]}\n\nReasoning:\n'


def reasoning_prompt(item, history):
    p=task_prefix(item)
    if history: p+=''.join(step+'\n' for step in history)
    return p


def direct_answer_prompt(item):
    return task_prefix(item).replace('Reasoning:\n','Answer: ')


def answer_prompt(item, history):
    return reasoning_prompt(item,history)+'Answer: '


def take_line(raw):
    raw = raw.split('\n',1)[0].strip()
    raw = re.sub(r'^\s*(?:Step\s*\d+\s*[:.)-]|[-*]\s+|\d+[.)]\s+)', '', raw, flags=re.I)
    return raw[:400].strip()


def split_generated_cot(raw):
    # Base models sometimes continue with a different unrelated question.
    text = re.split(r'(?im)^\s*(?:Question|Problem)\s*:', raw)[0]
    match=re.search(r'(?im)^\s*(?:Final\s+answer|Answer)\s*:\s*[A-D](?:\b|$)',text)
    if match: text=text[:match.end()]
    return text.strip()


def explicit_answer(raw):
    raw=split_generated_cot(raw)
    m=re.search(r'(?im)^\s*(?:Final\s+answer|Answer)\s*:\s*([A-D])\b',raw)
    return m.group(1).upper() if m else None


def stdz(v):
    a=np.asarray(v,dtype=float)
    a=a-np.mean(a)
    s=float(np.std(a))
    return a/s if s>1e-7 else np.zeros_like(a)


def softmax(v, temperature=1.0):
    v=np.asarray(v,dtype=float)/max(float(temperature),1e-5)
    v=v-np.max(v)
    x=np.exp(np.clip(v,-80,0))
    return x/np.sum(x)


def graph_laplacian(j):
    # Positive *predictive couplings* form a graph; negative couplings are
    # retained in the collective interaction but not in an unsigned Laplacian.
    w=np.maximum(0.0,np.asarray(j,dtype=float))
    w=(w+w.T)/2
    np.fill_diagonal(w,0)
    return np.diag(np.sum(w,axis=1))-w


def free_energy(q, b, j, temp, kappa, tau):
    q=np.asarray(q,dtype=float)
    l=graph_laplacian(j)
    entropy=float(np.dot(q,np.log(np.clip(q,1e-12,1.0))))
    return float(-np.dot(b,q)+temp*entropy-0.5*kappa*q@j@q+0.5*tau*q@l@q)


def collective_equilibrium(b,j,temp=0.85,kappa=0.7,tau=0.,iterations=100):
    """Stationary mean-field point of the proposed simplex free energy.

    F(q)=-b·q+T*sum(q log q)-kappa/2 q'Jq+tau/2 q'Lq.
    Fourier term uses eigendecomposition of the candidate graph Laplacian.
    This is NOT a physical DFT or a proof of truth.
    """
    b=np.asarray(b,dtype=float)
    j=np.asarray(j,dtype=float)
    l=graph_laplacian(j)
    if tau>0:
        # Explicit graph Fourier decomposition.
        eigenvalues,eigenvectors=np.linalg.eigh(l)
    q=softmax(b,temp)
    for _ in range(iterations):
        if tau>0:
            lq=eigenvectors @ (eigenvalues*(eigenvectors.T@q))
        else:
            lq=0.0
        proposal=softmax(b+kappa*(j@q)-tau*lq,temp)
        newq=0.5*q+0.5*proposal
        if np.max(np.abs(newq-q))<1e-8:
            q=newq;break
        q=newq
    return q,free_energy(q,b,j,temp,kappa,tau)


@dataclass
class Counters:
    generation_calls: int=0
    generated_tokens: int=0
    score_calls: int=0
    score_tokens: int=0


class FrozenLM:
    def __init__(self,model_name='Qwen/Qwen2.5-1.5B',device='auto',threads=4):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(threads)
        if device=='auto':device='cuda' if torch.cuda.is_available() else 'cpu'
        if device=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        self.device=device;self.torch=torch
        print(f'Loading FROZEN {model_name} on {device}')
        self.tokenizer=AutoTokenizer.from_pretrained(model_name)
        dtype=torch.float16 if device=='cuda' else torch.float32
        self.model=AutoModelForCausalLM.from_pretrained(model_name,dtype=dtype).to(device).eval()
        for p in self.model.parameters():p.requires_grad_(False)
        self.cache={}
        self.count=Counters()

    @property
    def eos(self):return self.tokenizer.eos_token_id

    def generation(self,prompt,seed,max_tokens=64,sample=True,stop_newline=True):
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList
        tok=self.tokenizer
        ids=tok(prompt,return_tensors='pt',add_special_tokens=False).input_ids.to(self.device)
        start=ids.shape[1]
        class NewlineStop(StoppingCriteria):
            def __call__(self,input_ids,scores,**kwargs):
                if input_ids.shape[-1]-start<2:return False
                return '\n' in tok.decode(input_ids[0,start:],skip_special_tokens=True)
        stop=StoppingCriteriaList([NewlineStop()]) if stop_newline else None
        # Seed by context and branch to make shared-prefix generations identical
        # across selection policies; does not guarantee GPU bitwise identity.
        torch.manual_seed(int(seed))
        if self.device=='cuda':torch.cuda.manual_seed_all(int(seed))
        kw=dict(max_new_tokens=max_tokens,do_sample=sample,pad_token_id=self.eos,
                eos_token_id=self.eos, use_cache=True)
        if sample:kw.update(temperature=0.85,top_p=0.95)
        if stop is not None:kw['stopping_criteria']=stop
        with torch.inference_mode():
            out=self.model.generate(ids,**kw)
        tail=out[0,start:]
        self.count.generation_calls+=1
        self.count.generated_tokens+=int(tail.numel())
        return tok.decode(tail,skip_special_tokens=True)

    def logp(self,prefix,continuation):
        """Mean autoregressive token logp; no gold or extra reward model."""
        key=(prefix,continuation)
        if key in self.cache:return self.cache[key]
        import torch
        tok=self.tokenizer
        a=tok.encode(prefix,add_special_tokens=False)
        b=tok.encode(continuation,add_special_tokens=False)
        if not a or not b:return -100.0
        # Score each continuation token against logits at preceding position.
        ids=torch.tensor([a+b],device=self.device,dtype=torch.long)
        with torch.inference_mode():
            # Qwen's full CausalLM forward projects the ENTIRE prompt to its
            # 150k-token vocabulary. Project only continuation positions to
            # avoid unnecessary GPU memory use on longer contexts.
            if hasattr(self.model,'model') and hasattr(self.model,'lm_head'):
                hidden=self.model.model(input_ids=ids,use_cache=False).last_hidden_state
                selected=hidden[0,len(a)-1:len(a)+len(b)-1,:]
                logits=self.model.lm_head(selected).float()
            else:
                logits=self.model(ids).logits[0,len(a)-1:-1,:].float()
            targets=torch.tensor(b,device=self.device,dtype=torch.long)
            lp=torch.log_softmax(logits,dim=-1).gather(-1,targets.unsqueeze(1)).squeeze(1)
        val=float(lp.mean().item())
        self.count.score_calls+=1
        self.count.score_tokens+=len(a)+len(b)
        if len(self.cache)<30000:self.cache[key]=val
        return val

    def choose_option(self,prompt):
        scores={x:self.logp(prompt,x) for x in 'ABCD'}
        return max('ABCD',key=lambda x:scores[x]),scores

    def final_answer(self,item,prompt,seed,max_tokens=96,sample=False):
        if has_choices(item):
            return self.choose_option(prompt)
        raw=self.generation(prompt,seed,max_tokens=max_tokens,
                            sample=sample,stop_newline=False)
        # The answer is arbitrary text, not a math-specific or option parser.
        raw=re.split(r'(?m)^\s*(?:Question|Problem):',raw)[0]
        raw=raw.split('\n\n')[0].strip()
        return raw[:800],None


def edge_predictive_gain(lm,item,source,target):
    """Conditional likelihood interaction; NOT entailment or a truth check."""
    p=task_prefix(item)
    first=lm.logp(p,target+'\n')
    second=lm.logp(p+source+'\n',target+'\n')
    return float(np.clip(second-first,-2.5,2.5))


def choose_step(lm,item,history,candidates,mode,args):
    prefix=reasoning_prompt(item,history)
    raw=np.array([lm.logp(prefix,s+'\n') for s in candidates])
    if mode=='likelihood':
        return int(np.argmax(raw)),dict(raw_scores=raw.tolist(),scores=raw.tolist(),
                                         selected_distribution=None,edges=[])
    # Graph includes directed dependencies on already accepted statements.
    history_gain=[]
    for s in candidates:
        gains=[edge_predictive_gain(lm,item,h,s) for h in history[-args.history_edges:]]
        history_gain.append(float(np.mean(gains)) if gains else 0.0)
    b=stdz(raw)+args.history_weight*stdz(history_gain)
    if mode=='graph':
        return int(np.argmax(b)),dict(raw_scores=raw.tolist(),scores=b.tolist(),
                           selected_distribution=None,history_gains=history_gain,edges=[])
    n=len(candidates);j=np.zeros((n,n),dtype=float)
    for i in range(n):
        for k in range(i+1,n):
            forward=edge_predictive_gain(lm,item,candidates[i],candidates[k])
            reverse=edge_predictive_gain(lm,item,candidates[k],candidates[i])
            # bounded signed statistical association, not a contradiction oracle
            j[i,k]=j[k,i]=math.tanh((forward+reverse)/3.0)
    tau=args.spectral_tau if mode=='spectral' else 0.0
    q,energy=collective_equilibrium(b,j,temp=args.temperature,
                                     kappa=args.kappa,tau=tau)
    edges=[{'from':i,'to':k,'type':'predictive_coupling',
            'weight':float(j[i,k])} for i in range(n) for k in range(i+1,n)]
    result=dict(raw_scores=raw.tolist(),scores=b.tolist(),history_gains=history_gain,
                selected_distribution=q.tolist(),free_energy=energy,edges=edges,
                graph_laplacian_eigenvalues=np.linalg.eigvalsh(graph_laplacian(j)).tolist())
    return int(np.argmax(q)),result


def candidate_steps(lm,item,history,step,args,cache):
    prefix=reasoning_prompt(item,history)
    key=(item['id'],tuple(history),step,args.branches,args.step_tokens)
    if key in cache:return cache[key]
    c=[];seen=set()
    for i in range(args.branches):
        seed=stable_seed(args.seed,item['id'],'online',history,step,i)
        raw=lm.generation(prefix,seed,max_tokens=args.step_tokens,sample=(i!=0),stop_newline=True)
        s=take_line(raw)
        if not s or s.lower() in seen:continue
        if re.fullmatch(r'(?i)(?:Answer|Final answer)\s*:\s*[A-D]\.?',s):
            # We want a reasoning step, not a final answer, at this stage.
            continue
        seen.add(s.lower());c.append(s)
    if not c:c=['I need to reason carefully from the question.']
    cache[key]=c
    return c


def online_policy(lm,item,mode,args,cache):
    history=[];trace=[]
    for t in range(args.steps):
        candidates=candidate_steps(lm,item,history,t,args,cache)
        which,diagnostic=choose_step(lm,item,history,candidates,mode,args)
        chosen=candidates[which]
        # Node IDs are (step,branch); previous accepted step forms a directed
        # dependency edge, while 'source' links indicate the shared question.
        # Neither kind of edge asserts the step is factually grounded/true.
        edges=[{'type':'alternative','from':f'cand:{i}', 'to':f'cand:{j}'}
               for i in range(len(candidates)) for j in range(i+1,len(candidates))]
        edges += [{'type':'conditional_on_question','from':'question','to':f'cand:{i}'}
                  for i in range(len(candidates))]
        if history:
            edges += [{'type':'depends_on_prior_context',
                       'from':f'accepted:{len(history)}','to':f'cand:{i}'}
                      for i in range(len(candidates))]
        for ed in diagnostic.pop('edges',[]):
            ed=dict(ed)
            ed['from']=f'cand:{ed["from"]}'
            ed['to']=f'cand:{ed["to"]}'
            edges.append(ed)
        trace.append(dict(step=t+1,candidates=candidates,selected_index=which,
                          selected=chosen,edges=edges,previous_nodes=list(history),
                          **diagnostic))
        history.append(chosen)
    answer,option_scores=lm.final_answer(
        item,answer_prompt(item,history),
        stable_seed(args.seed,item['id'],mode,'final'),
        max_tokens=args.final_tokens)
    return dict(prediction=answer,history=history,trace=trace,
                option_logprobs=option_scores)


def direct_and_baselines(lm,item,args):
    direct,ds=lm.final_answer(item,direct_answer_prompt(item),
                       stable_seed(args.seed,item['id'],'direct'),
                       max_tokens=args.final_tokens)
    prefix=task_prefix(item)
    raw=lm.generation(prefix,stable_seed(args.seed,item['id'],'greedy'),
                      max_tokens=args.baseline_tokens,sample=False,stop_newline=False)
    cut=split_generated_cot(raw)
    ex=explicit_answer(cut) if has_choices(item) else None
    if ex:
        cot=ex;cot_scores=None
    else:
        cot,cot_scores=lm.final_answer(item,prefix+cut+'\nAnswer: ',
              stable_seed(args.seed,item['id'],'cot-final'),max_tokens=args.final_tokens)
    vote=[cot]
    generated=[]
    for i in range(args.vote_extra):
        text=lm.generation(prefix,stable_seed(args.seed,item['id'],'extra',i),
                           max_tokens=args.baseline_tokens,sample=True,
                           stop_newline=False)
        snippet=split_generated_cot(text)
        pred=explicit_answer(snippet) if has_choices(item) else None
        if pred is None:
            pred,_=lm.final_answer(item,prefix+snippet+'\nAnswer: ',
                                   stable_seed(args.seed,item['id'],'extra-final',i),
                                   max_tokens=args.final_tokens)
        generated.append(dict(prediction=pred,text=snippet))
        vote.append(pred)
    counts=Counter(vote)
    most=max(counts.values())
    # For free-form outputs exact-string majority is often uninformative;
    # its tie breaker is the original CoT. This is diagnostic only.
    winner=cot if counts[cot]==most else next(k for k in vote if counts[k]==most)
    return dict(direct=dict(prediction=direct,option_logprobs=ds),
                cot=dict(prediction=cot,text=cut,option_logprobs=cot_scores),
                vote=dict(prediction=winner,choices=vote,details=generated))


def read_items(args):
    if args.input:
        data=[]
        path=Path(args.input)
        if path.suffix.lower()=='.jsonl':
            data=[json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        else:
            obj=json.loads(path.read_text())
            data=obj if isinstance(obj,list) else obj['problems']
    else:data=list(BUILTIN)
    for i,item in enumerate(data):
        validate_item(item)
        item.setdefault('id',f'q{i+1}')
        item.setdefault('domain','unspecified')
    if args.domains:
        domains={d.strip() for d in args.domains.split(',')}
        data=[x for x in data if x['domain'] in domains]
    start=args.start
    return data[start:] if args.questions==0 else data[start:start+args.questions]


def self_test():
    assert all(validate_item(dict(d)) for d in BUILTIN)
    assert not has_choices(BUILTIN[-1]) and has_choices(BUILTIN[0])
    assert 'answer' not in task_prefix(BUILTIN[0]).lower()
    assert take_line('Step 1: Check the evidence.\nStep 2')=='Check the evidence.'
    assert explicit_answer('Reasoning.\nFinal answer: C\nQuestion: unrelated')=='C'
    assert split_generated_cot('Line\nAnswer: B\nQuestion: unrelated')=='Line\nAnswer: B'
    a=np.array([-0.4,0.2,0.1]);j=np.array([[0,.8,-.5],[.8,0,.1],[-.5,.1,0.]])
    for tau in (0.0,0.4):
        q,f=collective_equilibrium(a,j,tau=tau)
        assert q.min()>0 and abs(q.sum()-1)<1e-10 and np.isfinite(f)
        perm=[2,0,1]
        q2,_=collective_equilibrium(a[perm],j[np.ix_(perm,perm)],tau=tau)
        assert np.allclose(q[perm],q2,atol=1e-7)
    assert np.all(np.linalg.eigvalsh(graph_laplacian(j))>-1e-9)
    assert stable_seed('a',1)==stable_seed('a',1)
    assert len({q['domain'] for q in BUILTIN})>=6
    assert 'No members' in BUILTIN[1]['options']['B']
    print('SELF-TEST PASSED: multiple domains, parser, no gold in prompts, '
          'deterministic seeds, permutation-invariant mean field, Laplacian PSD.')


def get_args():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--model',default='Qwen/Qwen2.5-1.5B')
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    p.add_argument('--input',help='JSONL or JSON problems with question/options/answer')
    p.add_argument('--domains',default='',help='Optional comma-separated domain filter')
    p.add_argument('--questions',type=int,default=3,help='0 = all')
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--branches',type=int,default=3)
    p.add_argument('--steps',type=int,default=2)
    p.add_argument('--step-tokens',type=int,default=48)
    p.add_argument('--baseline-tokens',type=int,default=144)
    p.add_argument('--final-tokens',type=int,default=96)
    p.add_argument('--vote-extra',type=int,default=3)
    p.add_argument('--modes',default='likelihood,graph,collective,spectral')
    p.add_argument('--history-edges',type=int,default=2)
    p.add_argument('--history-weight',type=float,default=0.5)
    p.add_argument('--kappa',type=float,default=0.7)
    p.add_argument('--temperature',type=float,default=0.85)
    p.add_argument('--spectral-tau',type=float,default=0.6)
    p.add_argument('--seed',type=int,default=20261122)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--output',default='qwen_universal_graph_results.json')
    p.add_argument('--show-graph',action='store_true')
    args=p.parse_args()
    if args.questions<0 or args.steps<1 or args.branches<2: p.error('questions>=0, steps>=1, branches>=2 required')
    valid={'likelihood','graph','collective','spectral'}
    modes=[m.strip() for m in args.modes.split(',')]
    if not modes or any(m not in valid for m in modes):p.error('modes: '+','.join(sorted(valid)))
    args.modes=list(dict.fromkeys(modes))
    return args


def main():
    args=get_args()
    if args.self_test:self_test();return
    items=read_items(args)
    if not items:raise SystemExit('No problems selected')
    lm=FrozenLM(args.model,args.device,args.threads)
    cache={};results=[]
    start=time.monotonic()
    print(f'Running {len(items)} problems in domains: '
          f'{sorted({i["domain"] for i in items})}; modes={args.modes}')
    for k,item in enumerate(items,1):
        print(f'\n[{k}/{len(items)}] ({item["domain"]}) {item["question"][:145]}',flush=True)
        counter_before=vars(lm.count).copy()
        pred=direct_and_baselines(lm,item,args)
        print('  direct',pred['direct']['prediction'],'CoT',pred['cot']['prediction'],
              'extra-vote',pred['vote']['prediction'])
        for mode in args.modes:
            r=online_policy(lm,item,mode,args,cache)
            pred[mode]=r
            print(' ',mode,'=>',r['prediction'], '| steps:', ' / '.join(r['history'])[:190],flush=True)
            if args.show_graph:
                for tr in r['trace']:
                    print(f'    step {tr["step"]}, picked {tr["selected_index"]+1}:')
                    for idx,s in enumerate(tr['candidates']):
                        dist=tr['selected_distribution']
                        val=(f' q={dist[idx]:.3f}' if dist else '')
                        mark='*' if idx==tr['selected_index'] else ' '
                        print(f'      {mark} {idx+1}: {s[:150]}{val}')
        # Crucial: only NOW is the answer/reference field accessed.
        gold=item.get('answer')
        if gold is None:
            counts={mode:None for mode in pred}
            print('  NO GOLD: open-ended outputs saved for human evaluation.',flush=True)
        else:
            if has_choices(item):
                gold=str(gold).upper()
                match=lambda val: val==gold
            else:
                norm=lambda x: re.sub(r'\s+',' ',str(x).strip()).casefold()
                match=lambda val: norm(val)==norm(gold)
            counts={mode:int(match(val['prediction'])) for mode,val in pred.items()}
            print('  EVAL (gold post-hoc only)=',gold,'correct=',counts,flush=True)
        usage={name:vars(lm.count)[name]-counter_before[name] for name in counter_before}
        results.append(dict(id=item['id'],domain=item['domain'],question=item['question'],
                            options=item['options'], gold=gold, predictions=pred,
                            accuracy=counts,compute=usage))
        artifact=dict(model=args.model,configuration={k:v for k,v in vars(args).items() if k!='input'},
                      results=results,total_compute=vars(lm.count),elapsed_s=time.monotonic()-start)
        Path(args.output).write_text(json.dumps(artifact,indent=2,ensure_ascii=False))
    print('\n========== CROSS-DOMAIN FROZEN MODEL EXPERIMENT ==========')
    evaluated=[x for x in results if x['accuracy']['cot'] is not None]
    for mode in ['direct','cot','vote']+args.modes:
        if not evaluated:continue
        successes=sum(x['accuracy'][mode] for x in evaluated)
        basefix=sum(x['accuracy'][mode] and not x['accuracy']['cot'] for x in evaluated)
        damaged=sum(not x['accuracy'][mode] and x['accuracy']['cot'] for x in evaluated)
        print(f'{mode:12s} {successes:2d}/{len(evaluated)} '
              f'({100*successes/len(evaluated):.1f}%) '
              f'wrong->right={basefix} right->wrong={damaged}')
    print('Per-domain results (very small counts are only diagnostics):')
    for domain in sorted({x['domain'] for x in results}):
        subset=[x for x in results if x['domain']==domain]
        checked=[x for x in subset if x['accuracy']['cot'] is not None]
        if not checked:
            print(' ',domain,': unscored, inspect text manually')
        else:
            print(' ',domain,':',' '.join(
                f'{m}={sum(x["accuracy"][m] for x in checked)}/{len(checked)}'
                for m in ['cot']+args.modes))
    print('Calls:',vars(lm.count),'elapsed:',round(time.monotonic()-start,1),'s')
    print('CAUTION: tests are hand-authored smoke tests, and statistical '
          'predictive coupling does not establish logical truth or novelty.')
    print('Saved:',str(Path(args.output).resolve()))

if __name__=='__main__':main()
