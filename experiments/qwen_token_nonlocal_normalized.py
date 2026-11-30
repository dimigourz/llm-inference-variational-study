#!/usr/bin/env python3
"""Frozen Qwen: question-conditioned, TOKEN-LEVEL nonlocal energy-guided decoding.

Every candidate next token is passed through the SAME frozen Qwen to obtain its
contextual hidden state.  It interacts with (1) every earlier answer token,
(2) the original question tokens, and (3) the global answer/question state.

The following is an INFERENCE HEURISTIC, not a correctness detector.

NEW --modes e3_normalized uses, for n generated tokens:
  score_norm = sum_t log P(y_t | Q,y_<t) / n^alpha
             + lambda * [2 / (n(n-1))] * sum_{i<j} K_NL(h_i,h_j)
             + mu * [1/(n M)] * sum_{i=1}^n sum_{k=1}^M cos(h_i,g_k)
where M is the number of original question tokens; NL=0 for n<2.
We compute the complete normalized score for EACH potential next token.
The change from the previous score is the exact incremental energy.
Unlike legacy E3, these interaction rewards do NOT accumulate with length.

Modes for paired comparison:
  beam          = original E0 (unchanged)
  no_global     = original E3 nonlocal + question (unchanged)
  e3_normalized_topk = normalization only; retains old top-k Q kernel
  e3_normalized = all-pairs / all-question-token normalized E3

Legacy score below is retained for reproducibility:

  R_t = log P_theta(y_t | Q,y_<t)
      + lambda * mean_{j<t} K_NL(h_t,h_j)
      + mu     * TopKMean_k K_Q(h_t,g_k)
      + gamma  * cos(mean_{j<=t} h_j, mean_k g_k)

  E(Y;Q) = -sum_t R_t.

The full nonlocal kernel is a redundancy-aware cosine:
  K_NL(u,v) = cos(u,v) - repulsion * max(cos(u,v)-threshold, 0)^2.
All similarities use fixed model hidden states (last layer by default), centered
by the initial prompt representation.  All learnable parameters are FROZEN.
The decoder keeps beam-size distinct prefixes; it is not a reranker of completed
responses.  There are NO gold labels, handcrafted solvers, or per-domain rules
in the inference path.  Benchmark gold is used only after decoding.

Usage:
  python qwen_token_nonlocal_normalized.py --self-test
  python qwen_token_nonlocal_normalized.py \\
      --model Qwen/Qwen2.5-1.5B --questions 2 \\
      --beam-size 2 --top-k 3 --max-new-tokens 64 \\
      --modes beam,full --show-paths --output token_pilot.json
  python qwen_token_nonlocal_normalized.py --question 'Why is the sky blue?' \\
      --modes beam,full --max-new-tokens 80

The cache path requires Hugging Face DynamicCache with batch_repeat_interleave
and batch_select_indices.  A slower, version-independent --no-cache mode uses
complete batched prefixes.  If the fast path fails, the run automatically
restarts from the beginning without cache, with a warning.

CAUTION: reward models based on embeddings can strongly prefer repetitive,
plausible but incorrect text.  Performance must be measured empirically.
"""
from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

BUILTIN = [
    {"id":"brenda","domain":"math",
     "question":"Brenda invests $300 at simple interest equal to three-quarters of the original amount per year. How much money does she have in total after 3 years?",
     "answer":"975"},
    {"id":"logic","domain":"logic",
     "question":"All members of Club R are artists. No artists are licensed pilots. Can any member of Club R be a licensed pilot? Explain briefly.",
     "answer":"No"},
    {"id":"factual","domain":"grounded_factual",
     "question":"Use only this notice: 'The archive is open Tuesday to Friday from 10:00 to 16:00, and Saturday from 11:00 to 14:00. It is closed Sunday and Monday.' A visitor arrives Monday at 12:00. Can the visitor enter?",
     "answer":"No"},
    {"id":"planning","domain":"planning",
     "question":"A product must be tested before it can be packaged, packaged before it can be labelled, and labelled before it can be shipped. Testing is complete; nothing else has been done. Which operation should happen next?",
     "answer":"Package the product"},
    {"id":"code","domain":"code",
     "question":"In Python, what value is printed by this code?\nitems = [1, 2]\nother = items\nother.append(3)\nprint(len(items))",
     "answer":"3"},
    {"id":"science","domain":"science",
     "question":"An ideal gas is in a rigid sealed container with a constant amount of gas. Its absolute temperature in kelvin doubles. What happens to its pressure?",
     "answer":"It doubles"},
]

MODES = {"beam", "full", "no_nonlocal", "no_question", "no_global",
         "only_nonlocal", "nonlocal_only", "question_only", "global_only", "reverse_nonlocal",
         "e3_normalized", "e3_normalized_topk"}


def vecnorm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1.e-8)


def safe_cos(x: np.ndarray, y: np.ndarray) -> float:
    a = vecnorm(np.asarray(x, dtype=np.float32).reshape(1,-1))[0]
    b = vecnorm(np.asarray(y, dtype=np.float32).reshape(1,-1))[0]
    return float(np.clip(a @ b, -1., 1.))


def nonlocal_interaction(h: np.ndarray, past: np.ndarray,
                         repulsion: float, threshold: float) -> float:
    if len(past) == 0:
        return 0.0
    sims = np.clip(past @ h, -1., 1.)
    kernels = sims - repulsion * np.maximum(sims-threshold, 0.)**2
    return float(np.mean(kernels))


def question_interaction(h: np.ndarray, question: np.ndarray, top: int) -> float:
    if not len(question):
        return 0.0
    sims = question @ h
    k = min(max(1,top),len(sims))
    if k == len(sims):
        return float(np.mean(sims))
    return float(np.mean(np.partition(sims, -k)[-k:]))


def normalized_sequence_score(logp: float, n: int, pair_sum: float,
                              question_mean_sum: float, alpha: float,
                              lambda_nl: float, mu_q: float) -> tuple[float, dict]:
    """Exact LENGTH-NORMALIZED E3 sequence score, valid for partial prefixes.

    Pairs involve answer-token hidden states only; each unordered pair is
    counted once.  Question similarity uses ALL original-question tokens.
    The score is recomputed at every expansion; it is not a sum of stale
    per-token averages. Its successive differences telescope exactly.
    """
    if n <= 0:
        return 0., {"model_normalized":0., "nonlocal_pair_mean":0.,
                    "question_cross_mean":0.}
    model_term = float(logp) / (n ** alpha)
    nl = (2. * pair_sum / (n * (n-1))) if n > 1 else 0.
    qr = question_mean_sum / n
    return (model_term + lambda_nl*nl + mu_q*qr,
            {"model_normalized":model_term,
             "nonlocal_pair_mean":float(nl),
             "question_cross_mean":float(qr)})


def prompt_ids(tokenizer, item: dict, prompt_style: str = "concise") -> tuple[list[int], tuple[int, int]]:
    """An arbitrary question; NEVER supply a choice list or reference answer."""
    enc = lambda s: list(tokenizer.encode(s, add_special_tokens=False))
    question = item["question"].strip()
    prefix = enc("Question:\n")
    qtokens = enc(question)
    if not qtokens:
        raise ValueError("Empty question after tokenization")
    if prompt_style == "legacy":
        suffix = enc("\nGive a clear answer, with brief reasoning if useful. "
                     "End with one line formatted 'Final answer: <your answer>'.\nResponse:\n")
    else:
        # Same instruction for all modes; no answer labels or gold knowledge.
        suffix = enc("\nAnswer the question directly. Use at most three short reasoning lines, then end with "
                     "'Final answer: <your answer>'. Avoid long introductions.\nResponse:\n")
    ids = prefix + qtokens + suffix
    return ids, (len(prefix), len(prefix)+len(qtokens))


_FINAL_FREE = re.compile(r"(?im)^[ \t]*final\s+answer\s*:[ \t]*([^\r\n]*)")
_BOXED = re.compile(r"\\boxed\s*\{\s*([^{}\n]+?)\s*\}")


def extract_answer(text: str, *, ended_by_eos: bool = False) -> dict:
    """Formatting-only extraction, independent of any expected answer.

    A partial final-answer line at the generation limit is NOT trusted. A
    completed earlier final-answer line or a closed LaTeX \\boxed{...} remains
    usable. An EOS can close the final line, but does not verify its correctness.
    """
    for match in reversed(list(_FINAL_FREE.finditer(text))):
        candidate = match.group(1).strip()
        if not candidate:
            continue
        line_ended = match.end() < len(text) and text[match.end()] in '\r\n'
        if line_ended or ended_by_eos:
            source = 'final_line' if line_ended else 'final_line_eos'
            return {'answer': candidate[:500], 'source': source,
                    'complete_format': True, 'unfinished_last_line': False}
    boxes = list(_BOXED.finditer(text))
    if boxes:
        # A closed \\boxed expression is syntactically complete; no computation
        # or expected answer is consulted. It might still contain a wrong value.
        last = boxes[-1]
        final_fragment = bool(_FINAL_FREE.search(text[last.end():]))
        return {'answer': last.group(1).strip()[:500], 'source': 'boxed',
                'complete_format': True, 'unfinished_last_line': final_fragment}
    pending = bool(_FINAL_FREE.search(text))
    return {'answer': None, 'source': None, 'complete_format': False,
            'unfinished_last_line': pending}


def parse_answer(text: str, item: dict | None = None,
                 ended_by_eos: bool = False) -> str | None:
    """Extract explicitly completed answer formatting, not a guessed result."""
    return extract_answer(text, ended_by_eos=ended_by_eos)['answer']


def reference_match(predicted: str | None, expected: str) -> bool:
    """Conservative post-hoc scorer, not part of inference.

    Allows currency amounts and a short yes/no followed by an explanation;
    nonnumeric paraphrases may be correct but are marked non-matching.
    """
    if not predicted:
        return False
    norm = lambda z: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.]+", " ", z.lower())).strip(" .")
    e, p = norm(str(expected)), norm(str(predicted))
    if e in ("yes", "no"):
        return bool(re.match(r"^" + re.escape(e) + r"\b", p))
    e_num = re.fullmatch(r"\d+(?:\.\d+)?", e)
    if e_num:
        m = re.search(r"(?<!\w)(?:\$\s*)?([0-9][0-9,]*(?:\.[0-9]+)?)(?!\w)", predicted)
        if not m:
            return False
        try:
            return abs(float(m.group(1).replace(",", "")) - float(e)) < 1.e-8
        except ValueError:
            return False
    return p == e


def is_finished(text: str, ids: list[int], eos_id: int | None,
                min_tokens: int) -> bool:
    """A completed FINAL ANSWER line permits early stopping.

    A boxed math result is retained as a fallback answer but does not stop
    decoding: the model might still be in the middle of its explanation.
    """
    if len(ids) < min_tokens:
        return False
    eos = eos_id is not None and ids[-1] == eos_id
    info = extract_answer(text, ended_by_eos=eos)
    return bool(info['answer'] is not None and
                (info['source'].startswith('final_line') or (eos and info['source'] == 'boxed')))


@dataclass
class Beam:
    tokens: list[int] = field(default_factory=list)
    history: np.ndarray | None = None
    hsum: np.ndarray | None = None
    logp: float = 0.0
    nl_sum: float = 0.0
    q_sum: float = 0.0
    global_sum: float = 0.0
    objective: float = 0.0
    done: bool = False
    next_logits: np.ndarray | None = None
    # Candidate index in the last expanded batch, for cache selecting.
    source_idx: int = -1
    text: str = ""
    trace: list[dict] = field(default_factory=list)
    pair_kernel_sum: float = 0.0
    question_mean_sum: float = 0.0
    is_normalized: bool = False

    def rank(self, alpha: float) -> float:
        # Normalized E3 already includes the model's length penalty; don't
        # divide the bounded interaction terms by sequence length again.
        if self.is_normalized:
            return self.objective
        n = max(len(self.tokens), 1)
        return self.objective / (n**alpha)

    def export(self, item: dict, alpha: float) -> dict:
        return {
            "text":self.text,
            "answer":parse_answer(self.text,item),
            "answer_source":extract_answer(self.text)["source"],
            "tokens":len(self.tokens),
            "terminated":self.done,
            "logp":round(self.logp,4),
            "nonlocal_sum":round(self.nl_sum,4),
            "question_sum":round(self.q_sum,4),
            "global_sum":round(self.global_sum,4),
            "objective":round(self.objective,4),
            "rank":round(self.rank(alpha),4),
            "token_trace":self.trace,
            "normalized":self.is_normalized,
            "pair_kernel_sum":self.pair_kernel_sum,
            "question_mean_sum":self.question_mean_sum,
        }


def mode_weights(mode: str, args) -> tuple[float, float, float]:
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode}; use one of {sorted(MODES)}")
    if mode == "beam": return 0.,0.,0.
    if mode in ("e3_normalized", "e3_normalized_topk"): return args.nonlocal_weight,args.question_weight,0.
    if mode == "no_nonlocal": return 0.,args.question_weight,args.global_weight
    if mode == "no_question": return args.nonlocal_weight,0.,args.global_weight
    if mode == "no_global": return args.nonlocal_weight,args.question_weight,0.
    # Both aliases use ONLY model token likelihood + answer-token nonlocal coupling.
    # No question-token or global-answer interaction energy is included.
    if mode in ("only_nonlocal", "nonlocal_only"): return args.nonlocal_weight,0.,0.
    if mode == "question_only": return 0.,args.question_weight,0.
    if mode == "global_only": return 0.,0.,args.global_weight
    if mode == "reverse_nonlocal": return -args.nonlocal_weight,args.question_weight,args.global_weight
    return args.nonlocal_weight,args.question_weight,args.global_weight


def model_forward(model, inp, cache=None, do_cache=True):
    kwargs = dict(input_ids=inp, use_cache=do_cache,
                  output_hidden_states=True, return_dict=True)
    if cache is not None:
        kwargs["past_key_values"] = cache
    # Modern Qwen/transformers supports computing only the last-position
    # vocabulary logits, saving substantial GPU memory in --no-cache mode.
    if hasattr(model,"forward"):
        params=inspect.signature(model.forward).parameters
        if "logits_to_keep" in params:
            kwargs["logits_to_keep"]=1
        elif "num_logits_to_keep" in params:
            kwargs["num_logits_to_keep"]=1
    with torch.inference_mode():
        return model(**kwargs)


def infer_one(model, tokenizer, item: dict, args, mode: str, device,
              use_cache: bool) -> tuple[dict,list[dict]]:
    # GOLD FIELD IS NEVER ACCESSED INSIDE THIS FUNCTION.
    pids, (start,end) = prompt_ids(tokenizer,item,getattr(args,"prompt_style","concise"))
    eos_id = getattr(tokenizer,"eos_token_id",None)
    hidden_layer = args.layer
    initial = model_forward(model, torch.tensor([pids],device=device),do_cache=use_cache)
    if initial.hidden_states is None:
        raise RuntimeError("This model did not return contextual hidden states")
    prompt_hidden = initial.hidden_states[hidden_layer][0].float().cpu().numpy()
    # A fixed centering vector diminishes the large common component in
    # transformer hidden states.  It is NOT learned and depends only on Q.
    center = np.mean(prompt_hidden,axis=0)
    qvecs = vecnorm(prompt_hidden[start:end] - center)
    qglobal = vecnorm(np.mean(qvecs,axis=0).reshape(1,-1))[0]
    next_logits = initial.logits[0,-1].float().cpu().numpy()
    cache = initial.past_key_values if use_cache else None
    if use_cache and (cache is None or not hasattr(cache,"batch_repeat_interleave")
                      or not hasattr(cache,"batch_select_indices")):
        raise RuntimeError("Installed transformers Cache lacks beam batch APIs; use --no-cache")
    active = [Beam(next_logits=next_logits)]
    finished: list[Beam] = []
    weights = mode_weights(mode,args)
    total_evaluated = 0
    calls = 1
    rejected_eos = 0
    last_active = active
    for step in range(args.max_new_tokens):
        if not active:
            break
        last_active = active
        # All current active beams have the same generation length.
        children: list[tuple[int,int,float]] = []
        for parent_i, parent in enumerate(active):
            logits = torch.tensor(parent.next_logits,dtype=torch.float32)
            logprobs = torch.log_softmax(logits,dim=-1)
            if eos_id is not None and step+1 < args.min_new_tokens and 0 <= eos_id < len(logprobs):
                logprobs[eos_id] = -float('inf')
            # Every parent uses the same candidate count, enabling batched
            # DynamicCache expansion.  Deterministic and no gold supervision.
            values, token_ids = torch.topk(logprobs,args.top_k)
            for v,tok in zip(values.tolist(),token_ids.tolist()):
                children.append((parent_i,int(tok),float(v)))
        if not children:
            break
        total_evaluated += len(children)
        if use_cache:
            # The parents won't be revisited. Expand cached states B->B*K.
            cache.batch_repeat_interleave(args.top_k)
            batch_input=torch.tensor([[tok] for _,tok,_ in children],device=device)
            out=model_forward(model,batch_input,cache=cache,do_cache=True)
        else:
            full_inputs = [pids+active[parent_i].tokens+[tok]
                           for parent_i,tok,_ in children]
            # All live beams are the same length; no padding needed.
            batch_input=torch.tensor(full_inputs,device=device)
            out=model_forward(model,batch_input,do_cache=False)
        calls += 1
        candidate_h=out.hidden_states[hidden_layer][:,-1,:].float().cpu().numpy()
        candidate_logits=out.logits[:,-1,:].float().cpu().numpy()
        candidate_beams=[]
        for child_i,(parent_i,tok,lp) in enumerate(children):
            parent=active[parent_i]
            h=vecnorm((candidate_h[child_i]-center).reshape(1,-1))[0]
            n=len(parent.tokens)
            prev=parent.history if parent.history is not None else np.empty((0,len(h)),dtype=np.float32)
            nl=nonlocal_interaction(h,prev,args.repulsion,args.redundancy_threshold)
            qr=question_interaction(h,qvecs,args.question_top)
            new_sum=h if parent.hsum is None else parent.hsum+h
            gl=safe_cos(new_sum,qglobal)
            new_history=np.concatenate((prev,h[None,:]),axis=0)
            logp=parent.logp+lp
            nl_sum=parent.nl_sum+nl
            q_sum=parent.q_sum+qr
            global_sum=parent.global_sum+gl
            # Sequence-level normalized E3 uses exact all-pairs and all
            # question-token averages, not the legacy per-token top-k reward.
            # Recomputing after each proposed token makes this a genuine
            # incremental normalized objective, not post-hoc reranking.
            pair_kernel_sum=parent.pair_kernel_sum + n*nl
            q_all=float(np.mean(qvecs @ h))
            # Controlled normalization-only ablation: keep original
            # top-k question-token kernel, merely average it over answer
            # length. The all-question-token variant follows the requested
            # 1/(n*M) normalization over the full cross-interaction matrix.
            q_increment=qr if mode == "e3_normalized_topk" else q_all
            question_mean_sum=parent.question_mean_sum + q_increment
            if mode in ("e3_normalized", "e3_normalized_topk"):
                objective, _=normalized_sequence_score(
                    logp,n+1,pair_kernel_sum,question_mean_sum,
                    args.length_penalty,weights[0],weights[1])
                delta_reward=objective - parent.rank(args.length_penalty) if n else objective
            else:
                objective=logp+weights[0]*nl_sum+weights[1]*q_sum+weights[2]*global_sum
                delta_reward=lp+weights[0]*nl+weights[1]*qr+weights[2]*gl
            new_tokens=parent.tokens+[tok]
            text=tokenizer.decode(new_tokens,skip_special_tokens=True)
            # A pretrained base model may emit EOS in the middle of a sentence.
            # Reject premature EOS from the live beam instead of returning it
            # as a falsely "complete" answer (the previous script did this).
            if eos_id is not None and tok == eos_id and parse_answer(text, item, ended_by_eos=True) is None:
                rejected_eos += 1
                continue
            done=is_finished(text,new_tokens,eos_id,args.min_new_tokens)
            token_trace=parent.trace+[{
                "token":tokenizer.decode([tok],skip_special_tokens=True),
                "logp":round(lp,4),"nonlocal":round(nl,4),
                "question":round(qr,4),"global":round(gl,4),
                "question_all":round(q_all,4),
                "delta_reward":round(delta_reward,4),
                "normalized_objective":round(objective,4) if mode in ("e3_normalized", "e3_normalized_topk") else None
            }]
            candidate_beams.append(Beam(tokens=new_tokens,history=new_history,
                hsum=new_sum,logp=logp,nl_sum=nl_sum,q_sum=q_sum,
                global_sum=global_sum,objective=objective,done=done,
                pair_kernel_sum=pair_kernel_sum,question_mean_sum=question_mean_sum,
                is_normalized=(mode in ("e3_normalized", "e3_normalized_topk")),
                next_logits=candidate_logits[child_i],source_idx=child_i,text=text,trace=token_trace))
        if use_cache:
            cache=out.past_key_values
        # A beam-search implementation needs BOTH live and finished pools;
        # otherwise it can discard early high-quality complete answers.
        finished.extend(b for b in candidate_beams if b.done)
        finished=sorted(finished,key=lambda b:b.rank(args.length_penalty),reverse=True)[:args.beam_size*3]
        alive=[b for b in candidate_beams if not b.done]
        alive.sort(key=lambda b:b.rank(args.length_penalty),reverse=True)
        active=alive[:args.beam_size]
        if use_cache and active:
            selected=torch.tensor([b.source_idx for b in active],dtype=torch.long,device=device)
            cache.batch_select_indices(selected)
        if args.verbose_steps and (step==0 or (step+1)%8==0):
            best=finished[0] if finished and (not active or finished[0].rank(args.length_penalty) >= active[0].rank(args.length_penalty)) else (active[0] if active else None)
            print(f"      mode={mode} step={step+1} active={len(active)} done={len(finished)} best_rank={best.rank(args.length_penalty):.3f}" if best else f"step={step+1}: none",flush=True)
        if not active:
            break
    # If all candidate tokens were rejected (e.g. only EOS), return the last
    # viable prefix as unfinished, rather than claiming a completed response.
    survivors = finished + active
    if not survivors:
        survivors = last_active
    pool=sorted(survivors,key=lambda b:b.rank(args.length_penalty),reverse=True)
    if not pool:
        raise RuntimeError("No candidate generated")
    # Prefer complete answers when any exist, regardless of unfinished
    # prefixes' high heuristic scores. Both beam and full use this policy.
    best=max(finished,key=lambda b:b.rank(args.length_penalty)) if finished else pool[0]
    # A token-limited partial "Final answer: $97" must not override an
    # earlier complete \boxed{975}. Record where an answer came from.
    ended_by_eos = bool(best.tokens and eos_id is not None and best.tokens[-1] == eos_id)
    answer_info = extract_answer(best.text, ended_by_eos=ended_by_eos)
    _, norm_terms=normalized_sequence_score(
        best.logp,len(best.tokens),best.pair_kernel_sum,
        best.question_mean_sum,args.length_penalty,
        args.nonlocal_weight,args.question_weight)
    return {
        "mode":mode,
        "answer":answer_info["answer"],
        "answer_source":answer_info["source"],
        "unfinished_final_line":answer_info["unfinished_last_line"],
        "answer_format_complete":answer_info["complete_format"],
        "text":best.text,
        "terminated":best.done,
        "hit_token_limit":not best.done and len(best.tokens)>=args.max_new_tokens,
        "stop_reason": ("answered" if best.done else
                        "token_limit" if len(best.tokens)>=args.max_new_tokens else
                        "no_valid_continuation"),
        "rejected_premature_eos":rejected_eos,
        "rank":round(best.rank(args.length_penalty),4),
        "generated_tokens":len(best.tokens),
        "weights":{"nonlocal":weights[0],"question":weights[1],"global":weights[2]},
        "scoring_definition":("normalized_pair_and_all_question_tokens" if mode == "e3_normalized"
                              else "normalized_pair_and_topk_question_tokens" if mode == "e3_normalized_topk"
                              else "legacy_sum_of_per_token_rewards"),
        "normalized_terms_diagnostic":{k:round(v,6) for k,v in norm_terms.items()},
        "candidate_token_evaluations":total_evaluated,
        "model_forward_calls":calls,
        "cache_used":use_cache,
        "components":{"model_logprob":round(best.logp,4),
                      "nonlocal":round(best.nl_sum,4),
                      "question":round(best.q_sum,4),
                      "global":round(best.global_sum,4)},
        "token_trace":best.trace,
        "top_beams":[b.export(item,args.length_penalty) for b in pool[:args.beam_size]],
    }, [b.export(item,args.length_penalty) for b in pool[:args.beam_size]]


def generate(model,tokenizer,item,args,mode,device):
    try:
        return infer_one(model,tokenizer,item,args,mode,device,not args.no_cache)
    except Exception as exc:
        if args.no_cache or args.strict_cache:
            raise
        print(f"    WARNING: cached decoding failed ({type(exc).__name__}: {str(exc)[:150]}). Restarting mode={mode} without cache.",flush=True)
        if device.type=='cuda':torch.cuda.empty_cache()
        return infer_one(model,tokenizer,item,args,mode,device,False)


def load_checkpoint(name,device):
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install transformers and accelerate in your Qwen environment") from exc
    tokenizer=AutoTokenizer.from_pretrained(name,trust_remote_code=False)
    dtype=torch.float16 if device.type=='cuda' else torch.float32
    model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=dtype,trust_remote_code=False)
    model.to(device)
    model.eval()
    return model,tokenizer


def load_items(args):
    if args.question:
        return [{"id":"custom","domain":"freeform","question":args.question}]
    if args.question_file:
        path=Path(args.question_file)
        if path.suffix.lower()=='.jsonl':
            items=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        else:
            items=json.loads(path.read_text())
            if isinstance(items,dict):items=items.get('questions',[items])
        for j,item in enumerate(items):
            if not isinstance(item,dict) or not item.get('question'):
                raise ValueError(f'Question {j} missing question text')
        return items[:args.questions] if args.questions > 0 else items
    return BUILTIN[:args.questions] if args.questions > 0 else BUILTIN


class _MockCache:
    def __init__(self,ids):self.ids=ids
    def batch_repeat_interleave(self,k):self.ids=self.ids.repeat_interleave(k,dim=0)
    def batch_select_indices(self,idx):self.ids=self.ids[idx]


class _MockTokenizer:
    eos_token_id=1
    def encode(self,s,add_special_tokens=False):return [ord(c)%120+2 for c in s]
    def decode(self,ids,skip_special_tokens=True):
        return ''.join(chr(int(i)-2) if 2<=int(i)<=121 else '' for i in ids)


class _MockOutput:
    def __init__(self,logits,hidden,cache):
        self.logits=logits;self.hidden_states=(hidden,hidden);self.past_key_values=cache


class _MockModel:
    """Tiny causal model to test decoding mechanics with/without cache."""
    def __call__(self,input_ids,use_cache,output_hidden_states,return_dict,past_key_values=None):
        if past_key_values is not None:
            ids=torch.cat([past_key_values.ids,input_ids],dim=1)
        else:
            ids=input_ids
        b,l=ids.shape
        ar=ids.float()
        # A contextual representation: depends on prior tokens, not gold.
        prefix=torch.cumsum(ar,dim=1)/(torch.arange(l,device=ar.device).float()+1.)[None,:]
        h=torch.stack([torch.sin(ar*.1),torch.cos(ar*.05),torch.sin(prefix*.03),
                       torch.cos(prefix*.08)],dim=-1)
        logits=torch.full((b,l,128),-12.,dtype=torch.float,device=ids.device)
        logits[:,:,-1]=-20.
        # A fixed small vocabulary: the first few candidate tokens vary.
        logits[:,:,ord('A')+2]=2.5
        logits[:,:,ord('B')+2]=2.3
        logits[:,:,ord('C')+2]=2.1
        logits[:,:,1]=1.5
        return _MockOutput(logits,h,_MockCache(ids.clone()) if use_cache else None)


def self_test():
    a=np.array([[1.,0.],[0.,1.]],dtype=np.float32)
    h=np.array([1.,0.],dtype=np.float32)
    assert abs(nonlocal_interaction(h,a,0.,.8)-.5)<1.e-6
    assert nonlocal_interaction(h,a,2.,.5)<.5  # redundancy penalized
    assert abs(question_interaction(h,a,1)-1.)<1.e-6
    assert abs(safe_cos(h,h)-1.)<1.e-6
    # At n=3 there are 3 unordered pairs. With pair sum=1.5,
    # its normalized average is 0.5; Q mean sum 0.9 -> 0.3.
    score, terms = normalized_sequence_score(-6.,3,1.5,.9,.7,.6,.5)
    assert abs(terms['nonlocal_pair_mean']-.5)<1e-7
    assert abs(terms['question_cross_mean']-.3)<1e-7
    assert abs(score-(-6./(3**.7)+.6*.5+.5*.3))<1e-7
    # The incremental normalized rewards telescope back to this SAME score.
    scores=[]
    for n0,lp0,ps,qs in [(1,-1.,0.,.2),(2,-2.5,.4,.5),(3,-6.,1.5,.9)]:
        sc,_=normalized_sequence_score(lp0,n0,ps,qs,.7,.6,.5)
        scores.append(sc)
    increments=[scores[0],scores[1]-scores[0],scores[2]-scores[1]]
    assert abs(sum(increments)-scores[-1])<1e-12
    p1,span1=prompt_ids(_MockTokenizer(),{"question":"A question"})
    p2,span2=prompt_ids(_MockTokenizer(),{"question":"Different question"})
    assert p1!=p2 and span1!=span2
    assert all(not x.get("options") for x in BUILTIN)
    assert parse_answer('Final answer: $975\n',BUILTIN[0])=='$975'
    assert parse_answer('Final answer: gravity\n',{"question":"Why?"})=='gravity'
    assert parse_answer('Reasoning without a final-answer line') is None
    # Regression from actual Brenda log: a valid boxed result must survive
    # a later unfinished final line after token-budget exhaustion.
    truncated = ("Annual interest = 225\nThree-year interest = 675\n"
                 "Final answer:\n\\[\\boxed{975}\\]\n"
                 "Final answer: Brenda has $97")
    tr = extract_answer(truncated)
    assert tr['answer']=='975' and tr['source']=='boxed' and tr['unfinished_last_line']
    assert extract_answer("Final answer: Brenda has $97")['answer'] is None
    assert extract_answer("Final answer: Brenda has $975\n")['answer']=='Brenda has $975'
    assert extract_answer("Final answer: 2",ended_by_eos=True)['answer']=='2'
    assert extract_answer("We find \\boxed{5}.")['answer']=='5'
    assert reference_match('$975', '975')
    assert reference_match('No, they cannot.', 'No')
    assert not reference_match('525', '975')
    assert not is_finished('Final answer:',[7,8,9],None,2)
    assert not is_finished('Final answer: 9',[7,8,9],None,2)
    assert is_finished('Final answer: 975\n',[7,8,9],None,2)
    assert not is_finished('The result is $67', [7,8,1], 1, 2)
    assert is_finished('Final answer: $975', [7,8,1], 1, 2)
    assert is_finished('Result: \\boxed{975}', [7,8,1], 1, 2)
    args=argparse.Namespace(layer=-1,max_new_tokens=4,min_new_tokens=2,
        top_k=2,beam_size=2,repulsion=1.5,redundancy_threshold=.8,
        question_top=2,length_penalty=.7,nonlocal_weight=.6,
        question_weight=.5,global_weight=.3,verbose_steps=False)
    model=_MockModel();tok=_MockTokenizer();item={'question':'What is A?'}
    for mode in ['beam','full','only_nonlocal','nonlocal_only','no_nonlocal','no_question','no_global','e3_normalized','e3_normalized_topk']:
        fast,_=infer_one(model,tok,item,args,mode,torch.device('cpu'),True)
        slow,_=infer_one(model,tok,item,args,mode,torch.device('cpu'),False)
        assert fast['text']==slow['text'],(mode,fast['text'],slow['text'])
        assert abs(fast['rank']-slow['rank'])<1.e-5
        assert fast['candidate_token_evaluations']>0
    assert mode_weights('only_nonlocal', args) == (args.nonlocal_weight, 0., 0.)
    assert mode_weights('nonlocal_only', args) == mode_weights('only_nonlocal', args)
    assert mode_weights('beam', args) == (0., 0., 0.)
    assert mode_weights('e3_normalized', args) == (args.nonlocal_weight,args.question_weight,0.)
    assert mode_weights('e3_normalized_topk', args) == mode_weights('e3_normalized', args)
    norm,_=infer_one(model,tok,item,args,'e3_normalized',torch.device('cpu'),False)
    terms=norm['normalized_terms_diagnostic']
    reconstructed=terms['model_normalized']+args.nonlocal_weight*terms['nonlocal_pair_mean']+args.question_weight*terms['question_cross_mean']
    assert abs(norm['rank']-reconstructed)<5e-4,(norm['rank'],reconstructed)
    assert norm['scoring_definition']=='normalized_pair_and_all_question_tokens'
    assert abs(sum(t['delta_reward'] for t in norm['token_trace'])-norm['rank'])<1e-3

    assert mode_weights('full', args) == (args.nonlocal_weight, args.question_weight, args.global_weight)
    only,_=infer_one(model,tok,item,args,'only_nonlocal',torch.device('cpu'),True)
    alias,_=infer_one(model,tok,item,args,'nonlocal_only',torch.device('cpu'),True)
    assert only['text']==alias['text']
    assert only['weights']['question']==only['weights']['global']==0
    # EOS deliberately enters the shortlist, but an incomplete response must
    # not be returned as a completed answer or terminate the run prematurely.
    eos_args=copy.copy(args)
    eos_args.top_k=4
    eos_case,_=infer_one(model,tok,item,eos_args,'only_nonlocal',torch.device('cpu'),True)
    assert eos_case['rejected_premature_eos'] > 0
    assert eos_case['stop_reason'] != 'answered'
    assert eos_case['answer'] is None
    zero=copy.copy(args)
    zero.nonlocal_weight=zero.question_weight=zero.global_weight=0.
    full,_=infer_one(model,tok,item,zero,'full',torch.device('cpu'),True)
    beam,_=infer_one(model,tok,item,zero,'beam',torch.device('cpu'),True)
    assert full['text']==beam['text']
    norm_zero,_=infer_one(model,tok,item,zero,'e3_normalized',torch.device('cpu'),True)
    assert norm_zero['text']==beam['text']
    assert abs(norm_zero['rank']-beam['rank'])<1e-6
    norm_zero_topk,_=infer_one(model,tok,item,zero,'e3_normalized_topk',torch.device('cpu'),True)
    assert norm_zero_topk['text']==beam['text']
    assert abs(norm_zero_topk['rank']-beam['rank'])<1e-6
    second,_=infer_one(model,tok,{"question":"What is B and why do we care?"},
                       args,'full',torch.device('cpu'),True)
    first,_=infer_one(model,tok,item,args,'full',torch.device('cpu'),True)
    assert abs(first['components']['global']-second['components']['global'])>1.e-3
    # Neither encoder/prompt/scorer has code paths to access gold.
    source=Path(__file__).read_text()
    inference_region=source.split('def infer_one(')[1].split('def generate(')[0]
    assert 'item["answer"]' not in inference_region and "item['answer']" not in inference_region
    print('SELF-TEST PASS: genuine normalized E3 telescoping, cache/full, zero-gold, EOS, parsing, legacy E0/E3 preserved')


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--model',default='Qwen/Qwen2.5-1.5B')
    ap.add_argument('--question',default=None,help='An arbitrary free-form question')
    ap.add_argument('--question-file',default=None,help='JSON or JSONL free-form questions, optional reference answer')
    ap.add_argument('--questions',type=int,default=2,help='Number of benchmark items (0=all)')
    ap.add_argument('--modes',default='beam,no_global,e3_normalized_topk,e3_normalized',help='Comma-separated: '+','.join(sorted(MODES)))
    ap.add_argument('--beam-size',type=int,default=2)
    ap.add_argument('--top-k',type=int,default=3)
    ap.add_argument('--max-new-tokens',type=int,default=256)
    ap.add_argument('--prompt-style',choices=['concise','legacy'],default='concise',help='Common prompt for all modes; concise puts the answer first')
    ap.add_argument('--min-new-tokens',type=int,default=4)
    ap.add_argument('--layer',type=int,default=-1)
    ap.add_argument('--length-penalty',type=float,default=.7)
    ap.add_argument('--nonlocal-weight',type=float,default=.6)
    ap.add_argument('--question-weight',type=float,default=.5)
    ap.add_argument('--global-weight',type=float,default=.3)
    ap.add_argument('--repulsion',type=float,default=1.5)
    ap.add_argument('--redundancy-threshold',type=float,default=.8)
    ap.add_argument('--question-top',type=int,default=4)
    ap.add_argument('--seed',type=int,default=2026)
    ap.add_argument('--no-cache',action='store_true',help='Slow full-prefix forward, compatible with all transformers')
    ap.add_argument('--strict-cache',action='store_true',help='Fail instead of retrying without cache')
    ap.add_argument('--show-paths',action='store_true')
    ap.add_argument('--show-token-scores',action='store_true')
    ap.add_argument('--verbose-steps',action='store_true')
    ap.add_argument('--output',default='qwen_token_energy_results.json')
    args=ap.parse_args()
    if args.self_test:
        self_test();return
    if args.beam_size<1 or args.top_k<1 or args.max_new_tokens<1:
        ap.error('beam-size, top-k, and max-new-tokens must be positive')
    if args.top_k<args.beam_size:
        ap.error('For this test use --top-k >= --beam-size')
    if args.min_new_tokens>args.max_new_tokens:
        ap.error('min-new-tokens cannot exceed max-new-tokens')
    modes=list(dict.fromkeys(m.strip() for m in args.modes.split(',') if m.strip()))
    if not modes or any(m not in MODES for m in modes):
        ap.error(f'Invalid --modes; choose from {sorted(MODES)}')
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Loading frozen {args.model} on {device} ...',flush=True)
    model,tokenizer=load_checkpoint(args.model,device)
    print(f'Beam={args.beam_size}, topK={args.top_k}, max tokens={args.max_new_tokens}, modes={modes}',flush=True)
    items=load_items(args)
    output={"config":vars(args),"device":str(device),"results":[]}
    for idx,item in enumerate(items,1):
        question=item['question']
        print(f'\n[{idx}/{len(items)}] {item.get("domain","freeform")}: {question[:105]}',flush=True)
        # Inference is supplied only public keys: gold cannot leak.
        public={k:v for k,v in item.items() if k not in ('answer','gold','label','correct')}
        result={"id":item.get('id',f'q{idx}'),"domain":item.get('domain','freeform'),
                "question":question,"modes":{}}
        for mode in modes:
            t0=time.monotonic()
            prediction,_=generate(model,tokenizer,public,args,mode,device)
            prediction['elapsed_s']=round(time.monotonic()-t0,2)
            if 'answer' in item:
                prediction['reference_answer_POST_HOC']=item['answer']
                prediction['reference_match_POST_HOC']=reference_match(prediction['answer'],item['answer'])
            result['modes'][mode]=prediction
            status = ("MATCH" if prediction.get('reference_match_POST_HOC') else "review") if 'answer' in item else 'ungraded'
            answer_preview = str(prediction['answer'] or '<no final-answer line>')[:40]
            finish = prediction['stop_reason']
            print(f"  {mode:18s} {answer_preview:40s} {status:8s} {finish:10s} rank={prediction['rank']:8.3f} evals={prediction['candidate_token_evaluations']} calls={prediction['model_forward_calls']} cache={prediction['cache_used']} time={prediction['elapsed_s']}s",flush=True)
            if args.show_paths:
                print('    FULL GENERATED TEXT BEGIN',flush=True)
                print(prediction['text'],flush=True)
                print('    FULL GENERATED TEXT END',flush=True)
                print(f"    TOKENS={prediction['generated_tokens']} TERMINATED={prediction['terminated']} LIMIT={prediction['hit_token_limit']} PARSED={prediction['answer']!r} SOURCE={prediction['answer_source']} UNFINISHED_FINAL={prediction['unfinished_final_line']}",flush=True)
                print('    RAW COMPONENTS (calculated even when weight is zero):',prediction['components'],flush=True)
                if mode in ('e3_normalized','e3_normalized_topk'):
                    print('    NORMALIZED TERMS:',prediction['normalized_terms_diagnostic'],flush=True)
            if args.show_token_scores:
                for step,t in enumerate(prediction['token_trace'],1):
                    print(f"      {step:3d} {t['token']!r:18s} logp={t['logp']:+.3f} NL={t['nonlocal']:+.3f} Q={t['question']:+.3f} G={t['global']:+.3f} total={t['delta_reward']:+.3f}",flush=True)
            Path(args.output).write_text(json.dumps(output|{'results':output['results']+[result]},indent=2,ensure_ascii=False))
        if 'full' in result['modes']:
            full_text=result['modes']['full']['text']
            print('  EXACT TEXT COMPARISON AGAINST FULL:',flush=True)
            for other_mode, other_pred in result['modes'].items():
                if other_mode=='full':
                    continue
                other_text=other_pred['text']
                if full_text==other_text:
                    print(f'    {other_mode:18s} IDENTICAL (entire response, not just preview)',flush=True)
                else:
                    k=0
                    for a,b in zip(full_text,other_text):
                        if a!=b:break
                        k+=1
                    around=24
                    f=full_text[max(0,k-around):k+around].replace('\n','\\n')
                    o=other_text[max(0,k-around):k+around].replace('\n','\\n')
                    print(f'    {other_mode:18s} DIFFERENT from character {k}: full={f!r} other={o!r}',flush=True)
        output['results'].append(result)
    Path(args.output).write_text(json.dumps(output,indent=2,ensure_ascii=False))
    if all('answer' in i for i in items):
        print('\nCONSERVATIVE REFERENCE MATCHES (not semantic accuracy; review paraphrases manually):',flush=True)
        for mode in modes:
            hit=sum(bool(r['modes'][mode].get('reference_match_POST_HOC')) for r in output['results'])
            print(f'  {mode:18s} {hit}/{len(output["results"])}',flush=True)
    print('Saved',args.output,flush=True)

if __name__=='__main__':
    main()
