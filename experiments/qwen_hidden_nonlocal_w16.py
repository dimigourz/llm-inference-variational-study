#!/usr/bin/env python3
"""Frozen-Qwen inference with MID-LAYER hidden-state interventions.

We do not literally add a vector to discrete text Y. Instead, at one selected
transformer layer, the current generated token's hidden representation changes:

    h'_t = h_t + alpha * N_W16(h_t, h_<t) + beta * I(h_t, h_question)

The remaining frozen transformer layers compute MODIFIED NEXT-TOKEN LOGITS.
Beam search then maximizes the actual log-probabilities produced by that model.
There are no additional decoding-energy rewards and no pretrained weight updates.

Modes: beam (untouched), hidden_nonlocal, hidden_question, hidden_both.
The question is always provided to the model; 'hidden_nonlocal' removes only
its EXTRA mid-layer question interaction.

This is an experimental inference intervention. It can worsen the model. None of
these scores measure correctness. Gold answers are used only after generation.

Typical run:
  python qwen_hidden_nonlocal_w16.py --self-test
  python qwen_hidden_nonlocal_w16.py --model Qwen/Qwen2.5-1.5B \\
    --questions 6 --modes beam,hidden_nonlocal,hidden_question,hidden_both \\
    --beam-size 2 --top-k 3 --max-new-tokens 192 --show-paths \\
    --output qwen15_hidden_intervention.json

Requirements: torch, transformers; optionally accelerate, CUDA.
"""
from __future__ import annotations
import argparse
import inspect
import json
import math
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

BUILTIN = [
    {"id":"brenda","domain":"math","question":"Brenda invests $300 at simple interest equal to three-quarters of the original amount per year. How much money does she have in total after 3 years?","answer":"975"},
    {"id":"logic","domain":"logic","question":"All members of Club R are artists. No artists are licensed pilots. Can any member of Club R be a licensed pilot? Explain briefly.","answer":"No"},
    {"id":"factual","domain":"grounded_factual","question":"Use only this notice: 'The archive is open Tuesday to Friday from 10:00 to 16:00, and Saturday from 11:00 to 14:00. It is closed Sunday and Monday.' A visitor arrives Monday at 12:00. Can the visitor enter?","answer":"No"},
    {"id":"planning","domain":"planning","question":"A product must be tested before it can be packaged, packaged before it can be labelled, and labelled before it can be shipped. Testing is complete; nothing else has been done. Which operation should happen next?","answer":"Package the product"},
    {"id":"code","domain":"code","question":"In Python, what value is printed by this code?\nitems = [1, 2]\nother = items\nother.append(3)\nprint(len(items))","answer":"3"},
    {"id":"science","domain":"science","question":"An ideal gas is in a rigid sealed container with a constant amount of gas. Its absolute temperature in kelvin doubles. What happens to its pressure?","answer":"It doubles"},
]
MODES = ('beam','hidden_nonlocal','hidden_question','hidden_both')
FINAL = re.compile(r'(?im)^\s*Final\s+answer\s*:\s*([^\n\r]*)')
BOX = re.compile(r'\\boxed\s*\{\s*([^{}\n]+)\s*\}')


def extract_answer(text: str, ended=False):
    """Formatting only: never consult the expected answer."""
    for m in reversed(list(FINAL.finditer(text))):
        value = m.group(1).strip()
        if value and (m.end() < len(text) and text[m.end()] in '\r\n' or ended):
            return value[:500]
    boxes = list(BOX.finditer(text))
    return boxes[-1].group(1).strip() if boxes else None


def reference_match(pred, gold):
    if pred is None: return False
    def norm(s):
        return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9.]+', ' ', str(s).lower())).strip(' .')
    p,e = norm(pred),norm(gold)
    if e in ('yes','no'):
        return bool(re.match(r'^'+e+r'\b',p))
    if re.fullmatch(r'\d+(?:\.\d+)?',e):
        m=re.search(r'(?<!\w)\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?)(?!\w)',str(pred))
        return m is not None and abs(float(m.group(1).replace(',',''))-float(e)) < 1.e-8
    return p == e


def rep4(ids):
    if len(ids)<4:return 0.
    groups=[tuple(ids[j:j+4]) for j in range(len(ids)-3)]
    return round((len(groups)-len(set(groups)))/len(groups),4)


def prompt_ids(tok, question, chat=False):
    """Exact question token span, omitting chat special tokens/instructions."""
    question=question.strip()
    if not question:raise ValueError('Question is empty')
    if chat:
        content=("Question:\n"+question+"\nAnswer directly, show brief reasoning if useful, "
                 "then finish with 'Final answer: <answer>'. Do not start another conversation.")
        messages=[{'role':'user','content':content}]
        if not getattr(tok,'chat_template',None):
            raise RuntimeError('Tokenizer has no chat template')
        rendered=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        if not getattr(tok,'is_fast',False):
            raise RuntimeError('Chat question span requires a FAST tokenizer')
        mapped=tok(rendered,add_special_tokens=False,return_offsets_mapping=True)
        ids=list(mapped['input_ids'])
        a=rendered.index('Question:\n')+len('Question:\n'); b=a+len(question)
        positions=[i for i,(u,v) in enumerate(mapped['offset_mapping']) if v>a and u<b]
        if not positions or positions!=list(range(positions[0],positions[-1]+1)):
            raise RuntimeError('Question alignment failed')
        canonical=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True)
        if hasattr(canonical,'get'):canonical=canonical['input_ids']
        if hasattr(canonical,'tolist'):canonical=canonical.tolist()
        if canonical and isinstance(canonical[0],list):canonical=canonical[0]
        if ids!=list(canonical):raise RuntimeError('Rendered prompt tokens differ from chat template tokens')
        return ids,(positions[0],positions[-1]+1)
    def enc(s):return list(tok.encode(s,add_special_tokens=False))
    p=enc('Question:\n'); q=enc(question)
    suffix=enc("\nAnswer directly. Give brief reasoning if useful, then end with 'Final answer: <answer>'.\nResponse:\n")
    if not q:raise RuntimeError('Question tokenized to an empty sequence')
    return p+q+suffix,(len(p),len(p)+len(q))


def stops(tok,chat):
    ids=set();e=getattr(tok,'eos_token_id',None)
    if isinstance(e,int) and e>=0:ids.add(e)
    if chat:
        i=tok.convert_tokens_to_ids('<|im_end|>')
        if isinstance(i,int) and i>=0 and i!=getattr(tok,'unk_token_id',None):ids.add(i)
    return ids


def decoder_layers(model):
    """Locate decoder blocks of Qwen2.5 (including PEFT-free standard HF models)."""
    inner=getattr(model,'model',None)
    layers=getattr(inner,'layers',None)
    if layers is None:
        raise RuntimeError('Unsupported architecture: expected model.model.layers (Qwen2.5)')
    return layers


def selected_layer(model, layer_spec):
    n=len(decoder_layers(model))
    if str(layer_spec).lower()=='middle':return n//2
    idx=int(layer_spec)
    if idx<0:idx+=n
    if not 0<=idx<n:raise ValueError(f'Invalid layer {layer_spec}; model has {n} decoder blocks')
    return idx


def unit(x):
    return F.normalize(x,dim=-1,eps=1.e-7)


def kernel_weights(cosines, kernel, temperature):
    if kernel=='cosine':
        # A softmax yields positive, normalized weights even for negative cosines.
        return torch.softmax(cosines / temperature,dim=-1)
    if kernel=='rbf':
        # For unit vectors, squared distance equals 2(1-cosine).
        return torch.softmax(-(1.-cosines)/(temperature*temperature),dim=-1)
    if kernel=='uniform':
        return torch.full_like(cosines,1.0/max(1,cosines.numel()))
    raise ValueError('Unknown kernel')


def field_vectors(current_raw, past_raw, question_raw, center, args, mode):
    """Return nonlocal and question displacement for one proposed answer token.

    This is a vector-valued intervention, not a scalar cosine reward. All vectors
    are obtained exclusively from the FROZEN model's middle-layer states.

    Both fields have units of hidden-state magnitude: the source vectors are
    centered/normalized, and displacements are scaled by ||current_raw||.
    """
    z=unit((current_raw-center).float())
    scale=current_raw.float().norm().clamp_min(1.e-6)
    nvec=torch.zeros_like(z);qvec=torch.zeros_like(z)
    if mode in ('hidden_nonlocal','hidden_both') and len(past_raw):
        past_raw=past_raw.to(current_raw.device)
        n=len(past_raw)
        # Candidate is distance 1 from the most recent previous answer token.
        lo=max(0,n-args.window)
        hi=max(0,n-args.skip)
        if lo<hi:
            src=unit((past_raw[lo:hi].float()-center))
            sim=torch.clamp(src@z,-1.,1.)
            w=kernel_weights(sim,args.kernel,args.temperature)
            nvec=scale*(torch.sum(w[:,None]*src,dim=0)-z)
    if mode in ('hidden_question','hidden_both') and question_raw.numel():
        src=unit(question_raw.float()-center)
        sim=torch.clamp(src@z,-1.,1.)
        k=min(args.question_top,sim.numel()) if args.question_top else sim.numel()
        if k<sim.numel():
            val,idx=torch.topk(sim,k)
            src=src[idx];sim=val
        w=kernel_weights(sim,args.kernel,args.temperature)
        qvec=scale*(torch.sum(w[:,None]*src,dim=0)-z)
    return nvec,qvec


class HiddenIntervention:
    """Forward hook at ONE decoder block; prompt preserved, generated tokens edited.

    The prompt is run unmodified and supplies fixed question representations.
    At a candidate-token forward, each candidate is edited IN PLACE IN THE
    COMPUTATIONAL GRAPH (via a cloned layer-output tensor, no weight changes).
    The remaining decoder blocks process the edited representation. Cached
    upper-layer K/V states then reflect the edits for each continuing branch.
    """
    def __init__(self,layer,args,mode):
        self.layer=layer;self.args=args;self.mode=mode
        self.phase='prompt';self.prompt_hidden=None;self.question_hidden=None
        self.center=None;self.parents=None;self.parent_histories=None
        self.raw_candidates=None;self.ratios=[]
        self.calls=0
        self.handle=layer.register_forward_hook(self.hook)

    def close(self):self.handle.remove()

    def hook(self,module,inputs,output):
        self.calls+=1
        tensor=output[0] if isinstance(output,tuple) else output
        if not isinstance(tensor,torch.Tensor) or tensor.ndim!=3:
            raise RuntimeError('Unexpected Qwen decoder-layer hook output type/shape')
        if self.phase=='prompt':
            self.prompt_hidden=tensor.detach()[0].float().clone()
            return None
        if self.phase!='candidate':return None
        if self.parents is None:raise RuntimeError('Candidates were not initialized')
        if tensor.shape[0]!=len(self.parents):
            raise RuntimeError(f'Hook got batch {tensor.shape[0]} instead of {len(self.parents)}')
        raw=tensor[:,-1,:].detach().float().clone()
        self.raw_candidates=raw
        if self.mode=='beam' or (self.args.alpha==0 and self.args.beta==0):
            return None  # Zero intervention must be exactly identical to original Qwen.
        modified=tensor.clone()
        for i,parent_idx in enumerate(self.parents):
            past=self.parent_histories[parent_idx]
            n,q=field_vectors(raw[i],past,self.question_hidden,self.center,self.args,self.mode)
            delta=self.args.alpha*n+self.args.beta*q
            # Hard numerical safety cap (NOT an accuracy / answer verification).
            max_norm=self.args.max_relative_step*raw[i].norm().clamp_min(1.e-6)
            delta_norm=delta.norm()
            if delta_norm>max_norm:
                delta=delta*(max_norm/delta_norm)
            self.ratios.append(float((delta.norm()/raw[i].norm().clamp_min(1.e-6)).item()))
            modified[i,-1,:]=(raw[i]+delta).to(modified.dtype)
        if isinstance(output,tuple):return (modified,)+output[1:]
        return modified


@dataclass
class Beam:
    ids:list[int]=field(default_factory=list)
    history:torch.Tensor|None=None   # mid-layer RAW generated-token states (on CPU)
    logp:float=0.
    next_logits:torch.Tensor|None=None   # CPU, vocab
    score:float=0.
    done:bool=False
    text:str=''
    source_idx:int=-1


def run_model(model,ids,cache=None,use_cache=True):
    opts=dict(input_ids=ids,use_cache=use_cache,return_dict=True)
    if cache is not None:opts['past_key_values']=cache
    params=inspect.signature(model.forward).parameters
    if 'logits_to_keep' in params:opts['logits_to_keep']=1
    elif 'num_logits_to_keep' in params:opts['num_logits_to_keep']=1
    with torch.inference_mode():return model(**opts)


def decode(model,tok,item,args,mode,device,use_cache=True):
    # Gold fields NEVER read in this function; only item['question'] is used.
    chat=args.chat_template=='on' or (args.chat_template=='auto' and 'instruct' in args.model.lower())
    pids,span=prompt_ids(tok,item['question'],chat)
    stop_ids=stops(tok,chat)
    layerid=selected_layer(model,args.layer)
    hook=HiddenIntervention(decoder_layers(model)[layerid],args,mode)
    t0=time.monotonic()
    try:
        hook.phase='prompt'
        prefill=run_model(model,torch.tensor([pids],device=device),use_cache=use_cache)
        if hook.prompt_hidden is None:raise RuntimeError('Hook failed to observe prompt states')
        hook.center=hook.prompt_hidden.mean(0)
        hook.question_hidden=hook.prompt_hidden[span[0]:span[1]]
        prompt_logit=prefill.logits[0,-1,:].float().cpu()
        cache=prefill.past_key_values if use_cache else None
        if use_cache and (cache is None or not hasattr(cache,'batch_repeat_interleave')
                          or not hasattr(cache,'batch_select_indices')):
            raise RuntimeError('Transformers cache lacks beam-batch operations; rerun with --no-cache')
        active=[Beam(next_logits=prompt_logit)]
        finished=[];candidate_evals=0;calls=1;rejected_eos=0;last_active=active
        for step in range(args.max_new_tokens):
            if not active:break
            last_active=active
            proposed=[]
            for j,b in enumerate(active):
                logp=torch.log_softmax(b.next_logits.float(),dim=-1)
                if step+1<args.min_new_tokens:
                    for s in stop_ids:
                        if 0<=s<logp.numel():logp[s]=-float('inf')
                vals,indices=torch.topk(logp,args.top_k)
                proposed.extend((j,int(t),float(v)) for t,v in zip(indices.tolist(),vals.tolist()))
            if not proposed:break
            candidate_evals+=len(proposed)
            hook.phase='candidate'
            hook.parents=[j for j,_,_ in proposed]
            hook.parent_histories=[b.history if b.history is not None else torch.empty((0,hook.center.numel()))
                                   for b in active]
            hook.raw_candidates=None
            if use_cache:
                cache.batch_repeat_interleave(args.top_k)
                binputs=torch.tensor([[tokid] for _,tokid,_ in proposed],device=device)
                o=run_model(model,binputs,cache,use_cache=True)
            else:
                binputs=torch.tensor([pids+active[j].ids+[tokid] for j,tokid,_ in proposed],device=device)
                # In full-prefix mode the layer hook MUST edit only the last token,
                # but earlier tokens' edited K/V states would be lost on recompute.
                # We deliberately disallow nonzero interventions without cache.
                if mode!='beam' and (args.alpha or args.beta):
                    raise RuntimeError('Mid-layer edits require KV cache; cannot safely recompute altered history')
                o=run_model(model,binputs,use_cache=False)
            calls+=1
            if hook.raw_candidates is None:
                raise RuntimeError('Hook did not capture raw candidate hidden states')
            raw_cpu=hook.raw_candidates.cpu()
            logits=o.logits[:,-1,:].float().cpu()
            children=[]
            for i,(parentidx,tokid,lp) in enumerate(proposed):
                parent=active[parentidx]
                newids=parent.ids+[tokid]
                text=tok.decode(newids,skip_special_tokens=True)
                ended=tokid in stop_ids
                ans=extract_answer(text,ended)
                if ended and ans is None:
                    rejected_eos+=1
                    continue
                # A newline completed FINAL line is sufficient to stop.
                m=list(FINAL.finditer(text))
                line_complete=bool(m and m[-1].group(1).strip() and
                                   m[-1].end()<len(text) and text[m[-1].end()] in '\r\n')
                done=len(newids)>=args.min_new_tokens and ans is not None and (ended or line_complete)
                hist=raw_cpu[i:i+1] if parent.history is None else torch.cat([parent.history,raw_cpu[i:i+1]],dim=0)
                child=Beam(ids=newids,history=hist,logp=parent.logp+lp,
                           next_logits=logits[i],done=done,text=text,source_idx=i)
                child.score=child.logp/(len(child.ids)**args.length_penalty)
                children.append(child)
            if use_cache:cache=o.past_key_values
            finished.extend(b for b in children if b.done)
            finished.sort(key=lambda x:x.score,reverse=True)
            finished=finished[:args.beam_size*3]
            alive=sorted((b for b in children if not b.done),key=lambda x:x.score,reverse=True)
            active=alive[:args.beam_size]
            if use_cache and active:
                cache.batch_select_indices(torch.tensor([b.source_idx for b in active],dtype=torch.long,device=device))
            if args.verbose_steps and (step+1)%16==0:
                best=finished[0] if finished else active[0] if active else None
                print(f'      {mode} {step+1} tokens; finished={len(finished)}; best={best.score if best else float("nan"):.3f}',flush=True)
            if not active:break
        survivors=finished+active if (finished or active) else last_active
        if not survivors:raise RuntimeError('No valid continuation')
        best=finished[0] if finished else max(survivors,key=lambda b:b.score)
        ended=bool(best.ids and best.ids[-1] in stop_ids)
        pred=extract_answer(best.text,ended)
        return {'mode':mode,'text':best.text,'answer':pred,'answered':best.done,
                'generated_tokens':len(best.ids),'terminated':best.done,
                'hit_token_limit':len(best.ids)>=args.max_new_tokens and not best.done,
                'model_logprob':round(best.logp,5),'rank':round(best.score,5),
                'repeated_4gram_fraction':rep4(best.ids),
                'candidate_token_evaluations':candidate_evals,'model_forward_calls':calls,
                'cache_used':use_cache,'rejected_premature_eos':rejected_eos,
                'layer':layerid,'intervention_count':len(hook.ratios),
                'mean_relative_perturbation':round(sum(hook.ratios)/len(hook.ratios),6) if hook.ratios else 0.,
                'max_relative_perturbation':round(max(hook.ratios),6) if hook.ratios else 0.,
                'question_token_span':list(span),'prompt_format':'chat' if chat else 'plain',
                'elapsed_s':round(time.monotonic()-t0,2)}
    finally:
        hook.close()


def read_questions(args):
    if args.question:return [{'question':args.question,'domain':'custom','id':'custom'}]
    if args.question_file:
        text=Path(args.question_file).read_text()
        if str(args.question_file).endswith('.jsonl'):
            items=[json.loads(x) for x in text.splitlines() if x.strip()]
        else:
            items=json.loads(text)
            if isinstance(items,dict):items=items.get('questions',[items])
        for x in items:
            if not isinstance(x,dict) or not x.get('question'):
                raise ValueError('Each item must be a dict with a question string')
        return items if args.questions<=0 else items[:args.questions]
    return BUILTIN if args.questions<=0 else BUILTIN[:args.questions]


def self_test():
    test_args=argparse.Namespace(window=16,skip=3,question_top=4,kernel='cosine',
                                 temperature=.25,alpha=.15,beta=.15,max_relative_step=.25)
    cur=torch.tensor([1.,0.,0.]);cen=torch.zeros(3)
    q=torch.tensor([[0.,1.,0.],[1.,0.,0.]])
    p=torch.stack([torch.tensor([float(j+1),float(j%3),.0]) for j in range(20)])
    n,v=field_vectors(cur,p,q,cen,test_args,'hidden_both')
    assert n.shape==v.shape==cur.shape and torch.isfinite(n).all() and torch.isfinite(v).all()
    a,b=field_vectors(cur,p,q,cen,test_args,'hidden_question')
    assert torch.allclose(a,torch.zeros_like(a)) and not torch.allclose(b,torch.zeros_like(b))
    a,b=field_vectors(cur,p,q,cen,test_args,'hidden_nonlocal')
    assert not torch.allclose(a,torch.zeros_like(a)) and torch.allclose(b,torch.zeros_like(b))
    test_args.skip=21
    a,b=field_vectors(cur,p,q,cen,test_args,'hidden_nonlocal')
    assert torch.allclose(a,torch.zeros_like(a))
    test_args.skip=3
    for kernel in ('cosine','rbf','uniform'):
        test_args.kernel=kernel
        a,b=field_vectors(cur,p,q,cen,test_args,'hidden_both')
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
    assert extract_answer('Final answer: $975\n')=='$975'
    assert extract_answer('Final answer: $97') is None
    assert extract_answer('Final answer: No',ended=True)=='No'
    assert extract_answer('No boxed result here') is None
    assert reference_match('$975','975')
    assert not reference_match('2','3')
    assert rep4([1,2,3,4,1,2,3,4])>0
    # Model-agnostic hook test. A frozen upper layer must get different output
    # when the hook injects a nonzero question vector in the middle.
    class MockBlock(torch.nn.Module):
        def __init__(self):
            super().__init__();self.lin=torch.nn.Linear(3,3,bias=False)
            with torch.no_grad():self.lin.weight.copy_(torch.eye(3))
        def forward(self,x):return self.lin(x)
    block=MockBlock();upper=MockBlock()
    for layer in (block,upper):
        for param in layer.parameters():param.requires_grad_(False)
    test_args.kernel='cosine'
    ed=HiddenIntervention(block,test_args,'hidden_both')
    try:
        ed.phase='prompt';upper(block(torch.tensor([[[2.,0.,0.],[0.,2.,0.]]])))
        ed.center=torch.zeros(3);ed.question_hidden=torch.tensor([[0.,2.,0.]])
        ed.phase='candidate';ed.parents=[0];ed.parent_histories=[torch.zeros((0,3))]
        raw=torch.tensor([[[2.,0.,0.]]])
        patched=upper(block(raw));assert not torch.allclose(patched,upper(raw))
        assert ed.raw_candidates.shape==(1,3) and ed.ratios[-1]>.0
    finally:ed.close()
    off=HiddenIntervention(block,test_args,'beam')
    try:
        off.phase='candidate';off.parents=[0];off.parent_histories=[torch.zeros((0,3))]
        assert torch.equal(upper(block(raw)),upper(raw))
    finally:off.close()
    # End-to-end mock forward with a real nn.Module decoder hook and mutable
    # cache, so the beam/cache/hook plumbing is exercised without Qwen weights.
    class MockCache:
        def __init__(self, ids):self.ids=ids
        def batch_repeat_interleave(self,k):self.ids=self.ids.repeat_interleave(k,dim=0)
        def batch_select_indices(self,idx):self.ids=self.ids[idx]
    class MockTokenizer:
        eos_token_id=1
        def encode(self,s,add_special_tokens=False):
            return [2+(ord(c)%125) for c in s]
        def decode(self,ids,skip_special_tokens=True):
            return ''.join(chr(i-2) for i in ids if 2<=i<=126)
    class MockModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model=torch.nn.Module()
            self.model.layers=torch.nn.ModuleList([MockBlock(),MockBlock(),MockBlock()])
            self.embed=torch.nn.Embedding(128,3)
            self.proj=torch.nn.Linear(3,128,bias=False)
            with torch.no_grad():
                torch.manual_seed(19)
                self.embed.weight.normal_(0,.4)
                self.proj.weight.normal_(0,.25)
            for param in self.parameters():param.requires_grad_(False)
        def forward(self,input_ids,use_cache=True,return_dict=True,past_key_values=None,logits_to_keep=1):
            full=(torch.cat([past_key_values.ids,input_ids],dim=1)
                  if past_key_values is not None else input_ids)
            z=self.embed(input_ids)
            for blk in self.model.layers:z=blk(z)
            logits=self.proj(z[:,-1:,:])
            logits[...,ord('x')+2]+=2.0
            logits[...,ord('y')+2]+=1.5
            class Result:pass
            out=Result();out.logits=logits
            out.past_key_values=MockCache(full.clone()) if use_cache else None
            return out
    mock=MockModel();mocktok=MockTokenizer()
    demo=argparse.Namespace(model='Mock-Base',chat_template='off',layer='middle',
        max_new_tokens=5,min_new_tokens=2,top_k=3,beam_size=2,
        length_penalty=.7,window=16,skip=3,question_top=4,kernel='cosine',
        temperature=.25,alpha=.15,beta=.15,max_relative_step=.25,verbose_steps=False)
    public={'question':'What is the result?'}
    m0=decode(mock,mocktok,public,demo,'beam',torch.device('cpu'),True)
    m0_slow=decode(mock,mocktok,public,demo,'beam',torch.device('cpu'),False)
    assert m0['text']==m0_slow['text']
    assert m0['model_forward_calls']>1
    for mode in ('hidden_nonlocal','hidden_question','hidden_both'):
        testresult=decode(mock,mocktok,public,demo,mode,torch.device('cpu'),True)
        assert testresult['candidate_token_evaluations']>0
        assert testresult['max_relative_perturbation']<=demo.max_relative_step+1e-5
    zero=argparse.Namespace(**vars(demo));zero.alpha=zero.beta=0.
    zeroresult=decode(mock,mocktok,public,zero,'hidden_both',torch.device('cpu'),True)
    assert zeroresult['text']==m0['text']
    assert zeroresult['model_logprob']==m0['model_logprob']
    assert all('options' not in x for x in BUILTIN)
    assert 'answer' not in inspect.signature(decode).parameters
    print('SELF-TEST PASS: W16 span, modes, kernels, hook, zero-intervention identity, answer parsing')


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--model',default='Qwen/Qwen2.5-1.5B')
    p.add_argument('--chat-template',choices=['auto','on','off'],default='auto')
    p.add_argument('--questions',type=int,default=2,help='Built-in questions; 0=all (or all questions in JSONL)')
    p.add_argument('--question',type=str)
    p.add_argument('--question-file',type=str)
    p.add_argument('--modes',default='beam,hidden_nonlocal,hidden_question,hidden_both')
    p.add_argument('--layer',default='middle',help='Decoder block index or middle')
    p.add_argument('--beam-size',type=int,default=2)
    p.add_argument('--top-k',type=int,default=3)
    p.add_argument('--max-new-tokens',type=int,default=192)
    p.add_argument('--min-new-tokens',type=int,default=4)
    p.add_argument('--length-penalty',type=float,default=.7)
    p.add_argument('--window',type=int,default=16,help='Interaction window W16')
    p.add_argument('--skip',type=int,default=3,help='Exclude 3 immediately preceding tokens')
    p.add_argument('--kernel',choices=['cosine','rbf','uniform'],default='cosine')
    p.add_argument('--temperature',type=float,default=.25,help='Kernel softmax temperature')
    p.add_argument('--question-top',type=int,default=4,help='Most similar question tokens; 0=all')
    p.add_argument('--alpha',type=float,default=.15,help='Nonlocal hidden displacement coefficient')
    p.add_argument('--beta',type=float,default=.15,help='Question hidden displacement coefficient')
    p.add_argument('--max-relative-step',type=float,default=.25,help='Cap joint hidden correction to fraction of current hidden norm')
    p.add_argument('--no-cache',action='store_true',help='Only supports unmodified beam; hidden edits require cached K/V')
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--show-paths',action='store_true')
    p.add_argument('--verbose-steps',action='store_true')
    p.add_argument('--output',default='qwen15_hidden_intervention.json')
    args=p.parse_args()
    if args.self_test:self_test();return
    if args.beam_size<1 or args.top_k<args.beam_size or args.max_new_tokens<1 or args.min_new_tokens>args.max_new_tokens:
        p.error('Require beam-size>=1, top-k>=beam-size, max-new-tokens>=min-new-tokens')
    if args.window<1 or args.skip<0 or args.skip>=args.window or args.temperature<=0:
        p.error('Require window>skip>=0 and temperature>0')
    if args.alpha<0 or args.beta<0 or not 0<args.max_relative_step<1.:
        p.error('Require alpha,beta >=0 and 0<max-relative-step<1')
    modes=list(dict.fromkeys(x.strip() for x in args.modes.split(',') if x.strip()))
    if not modes or any(x not in MODES for x in modes):p.error(f'Modes: {MODES}')
    if args.no_cache and any(x!='beam' for x in modes):
        p.error('--no-cache is only safe for beam; mid-layer interventions require cached K/V')
    from transformers import AutoModelForCausalLM,AutoTokenizer
    random.seed(args.seed);torch.manual_seed(args.seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dtype=torch.float16 if device.type=='cuda' else torch.float32
    print(f'Loading frozen {args.model} on {device} ...',flush=True)
    tok=AutoTokenizer.from_pretrained(args.model,trust_remote_code=False)
    try:model=AutoModelForCausalLM.from_pretrained(args.model,dtype=dtype,trust_remote_code=False)
    except TypeError:model=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=dtype,trust_remote_code=False)
    model.to(device).eval()
    for param in model.parameters():param.requires_grad_(False)
    layer_id=selected_layer(model,args.layer)
    print(f'Hidden layer={layer_id}/{len(decoder_layers(model))}; ' 
          f'window={args.skip+1}..{args.window}; alpha={args.alpha}; beta={args.beta}; modes={modes}',flush=True)
    items=read_questions(args)
    results=[]
    for idx,item in enumerate(items,1):
        print(f'\n[{idx}/{len(items)}] {item.get("domain","freeform")}: {item["question"][:95]}',flush=True)
        public={'question':item['question']}
        record={'id':item.get('id',f'q{idx}'),'domain':item.get('domain','freeform'),'question':item['question'],'modes':{}}
        for mode in modes:
            # Every mode starts with a fresh KV cache and the EXACT SAME question.
            response=decode(model,tok,public,args,mode,device,not args.no_cache)
            if 'answer' in item:
                response['reference_answer_POST_HOC']=item['answer']
                response['reference_match_POST_HOC']=reference_match(response['answer'],item['answer'])
            record['modes'][mode]=response
            label='MATCH' if response.get('reference_match_POST_HOC') else 'review'
            print(f'  {mode:18s} {str(response["answer"] or "<none>")[:39]:39s} {label:7s}'
                  f' {response["generated_tokens"]:3d}tok rep4={response["repeated_4gram_fraction"]:.2f}'
                  f' perturb={response["mean_relative_perturbation"]:.3f}'
                  f' calls={response["model_forward_calls"]} time={response["elapsed_s"]:.1f}s',flush=True)
            if args.show_paths:
                print('    --- COMPLETE TEXT ---\n'+response['text']+'\n    --- END ---',flush=True)
            Path(args.output).write_text(json.dumps({'config':vars(args),'results':results+[record]},indent=2,ensure_ascii=False))
        results.append(record)
    Path(args.output).write_text(json.dumps({'config':vars(args),'results':results},indent=2,ensure_ascii=False))
    print('\nSaved',args.output,flush=True)
    if all('answer' in item for item in items):
        print('Conservative exact-reference counts (manual review for paraphrases):',flush=True)
        for mode in modes:
            print(f'  {mode:18s} {sum(bool(r["modes"][mode].get("reference_match_POST_HOC")) for r in results)}/{len(results)}',flush=True)

if __name__=='__main__':main()
