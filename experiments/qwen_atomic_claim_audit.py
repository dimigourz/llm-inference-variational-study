#!/usr/bin/env python3
"""Frozen Qwen2.5-0.5B: whole-sentence vs atomic-claim verification.

Uses cached correct/incorrect Qwen trajectories from qwen_quick_results.json.
Neither true answer nor which candidate is correct is passed to the verifier.
The experiment measures preference/ranking and prints individual judgments;
there are NO human gold labels for individual claims, so this is NOT a valid
measurement of claim-level accuracy without manual annotation.

Requires torch, transformers. Uses only local cached trajectories and Qwen.

Quick run:
  python qwen_atomic_claim_audit.py --input qwen_quick_results.json --pairs 2
Fuller pilot:
  python qwen_atomic_claim_audit.py --input qwen_quick_results.json --pairs 4
Inspect deterministic splitter without a model:
  python qwen_atomic_claim_audit.py --self-test
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

# Deliberately retain the original solution's wording. In particular, never
# change numbers in a claim to make it 'correct' during decomposition.
SENT_BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=(?:["“(]*[A-Z]|\d+\s*[.)]\s))')
PREFIX = re.compile(r'^\s*(?:[-*]|\d+[.)])\s*')
STOP_AFTER = re.compile(r'(?im)^\s*(?:Question\s*:|You are an AI assistant)')
FINAL = re.compile(r'(?i)^\s*(?:final\s+answer\s*:|answer\s*:)')
NUMBER = re.compile(r'(?<![\w.])-?\$?\d[\d,]*(?:\.\d+)?(?:/\d+)?')


def sentences(text: str, maximum: int) -> list[str]:
    m = STOP_AFTER.search(text)
    if m: text = text[:m.start()]
    out = []
    for line in text.splitlines():
        line = PREFIX.sub('', line.strip())
        if not line or FINAL.match(line):
            continue  # final-answer line is outcome, not a reasoning step
        out.extend(c.strip() for c in SENT_BOUNDARY.split(line) if c.strip())
        if len(out) >= maximum: break
    return out[:maximum]


def rule_atoms(sentence: str, maximum: int) -> list[str]:
    """Conservative, non-generative split. Does not claim perfect atomicity."""
    text = sentence.strip()
    # Split explicitly marked inferences, NOT generic 'and' (can split numbers).
    parts = re.split(r'(?i)(?<=,)[ ]+(?:so|therefore|hence|thus)[, ]+|;\s*', text)
    if len(parts) == 1:
        parts = re.split(r'(?i)\s+so\s+(?=(?:the|she|he|they|there|it|we|[A-Z]))', text)
    parts = [p.strip(' .;,') for p in parts if p.strip(' .;,')]
    return parts[:maximum] or [text]


def numeric_values(text: str):
    return set(re.findall(r'-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?', text))


def faithful_numeric(source: str, claims: list[str]) -> bool:
    # Only a necessary check: claims can be unfaithful without changing numbers.
    original = numeric_values(source)
    recovered = set()
    for cl in claims:
        nums = numeric_values(cl)
        if not nums <= original:
            return False
        recovered.update(nums)
    return recovered == original


def read_pairs(path: str, n: int, phase: str):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    rows = [r for r in data.get('items', []) if r.get('phase') == phase
            and all(k in r for k in ('qid', 'question', 'correct_text', 'incorrect_text'))]
    unique, used, extras = [], set(), []
    seen = set()
    for r in rows:
        key = (r['qid'], r['correct_text'], r['incorrect_text'])
        if key in seen: continue
        seen.add(key)
        if r['qid'] in used: extras.append(r)
        else:
            unique.append(r)
            used.add(r['qid'])
    rows = unique + extras
    if n > 0: rows = rows[:n]
    return rows


# Class-label order is rotated across prompts to reduce, not eliminate, prior
# A/B/C bias. This is inference-only conditional likelihood classification.
CLASSES = ('SUPPORTED', 'CONTRADICTED', 'NOT_ESTABLISHED')
EXAMPLES = [
  ('Maya has 7 apples and gives away 2. How many remain?', '(none)',
   'Maya starts with 7 apples.', 'SUPPORTED'),
  ('Maya has 7 apples and gives away 2. How many remain?', '(none)',
   'Maya has 7 + 2 = 9 apples remaining.', 'CONTRADICTED'),
  ('Maya has 7 apples and gives away 2. How many remain?', '(none)',
   'Maya has 3 sisters.', 'NOT_ESTABLISHED'),
  ('A box has 40 sweets. A child eats 20%. How many remain?', '(none)',
   'The child ate 40 * 0.20 = 8 sweets.', 'SUPPORTED'),
  ('A box has 40 sweets. A child eats 20%. How many remain?', '(none)',
   'The child ate 20 * 0.20 = 4 sweets.', 'CONTRADICTED'),
  ('Ten students brought books. How many pencils do they have?', '(none)',
   'They have 20 pencils.', 'NOT_ESTABLISHED'),
]


def verdict_prompt(question: str, earlier: list[str], claim: str, offset: int,
                   max_history: int):
    ordered = [CLASSES[(i+offset) % 3] for i in range(3)]
    letter = {cl: chr(65+i) for i, cl in enumerate(ordered)}
    hdr = (
        'Determine whether ONE claim follows from the problem and established steps.\n'
        'SUPPORTED: directly given, or a valid inference/calculation.\n'
        'CONTRADICTED: conflicts with the problem or the verified calculation.\n'
        'NOT_ESTABLISHED: neither established nor contradicted from the available facts.\n'
        'Check WHICH quantities are used, not just the arithmetic.\n'
        f'A={ordered[0]}; B={ordered[1]}; C={ordered[2]}.\n'
        'Return only the letter.\n\n')
    demos = ''
    for q, prior, c, label in EXAMPLES:
        demos += f'Problem: {q}\nEarlier: {prior}\nClaim: {c}\nLabel: {letter[label]}\n\n'
    context = (' '.join(earlier)[-max_history:] if earlier else '(none)')
    return hdr + demos + f'Problem: {question}\nEarlier: {context}\nClaim: {claim}\nLabel:' , letter


def classify(model, tok, question, earlier, claim, device, max_history):
    import torch
    # The same claim is scored under all three permutations of label meanings.
    probs_all, choices = [], []
    for offset in range(3):
        prompt, mapping = verdict_prompt(question, earlier, claim, offset, max_history)
        ids = tok(prompt, return_tensors='pt', add_special_tokens=False).input_ids.to(device)
        with torch.inference_mode():
            last_logits = model(ids, use_cache=False).logits[0, -1].float()
        # Robust to rare tokenizers that split ' A', ' B', etc: calculate the
        # entire continuation log-likelihood if necessary.
        encoded = [tok(' '+x, add_special_tokens=False).input_ids for x in 'ABC']
        if all(len(e)==1 for e in encoded):
            values = [float(last_logits[e[0]].item()) for e in encoded]
        else:
            values=[]
            for label in 'ABC':
                tail = tok(' '+label, return_tensors='pt', add_special_tokens=False).input_ids.to(device)
                joined = torch.cat([ids,tail],dim=1)
                with torch.inference_mode():
                    logits = model(joined, use_cache=False).logits[0, ids.shape[1]-1:-1].float()
                lp = torch.log_softmax(logits, dim=-1)
                values.append(float(lp.gather(1,tail[0].unsqueeze(-1)).sum().item()))
        values = torch.tensor(values, dtype=torch.float32).softmax(-1).tolist()
        class_probs = {cls:values[ord(mapping[cls])-65] for cls in CLASSES}
        probs_all.append(class_probs)
        choices.append(max(class_probs, key=class_probs.get))
    avg = {cl:sum(p[cl] for p in probs_all)/3 for cl in CLASSES}
    decision=max(avg,key=avg.get)
    return {'claim':claim, 'decision':decision,
            'probabilities':{k:round(v,4) for k,v in avg.items()},
            'label_order_agreement':len(set(choices))==1,
            'by_order':choices,
            'support_margin':round(avg['SUPPORTED']-max(avg['CONTRADICTED'],avg['NOT_ESTABLISHED']),4)}


DECOMP_DEMOS = '''Split the new sentence into the smallest factual or mathematical claims.\nPreserve its wording, numbers, and mistakes. DO NOT evaluate or correct claims.\nReturn one claim per line starting with "- ".\n\nProblem: A box contains 40 books. Someone takes 20%.\nSentence: Twenty percent of 40 is 8, so 32 books remain.\nClaims:\n- Twenty percent of 40 is 8.\n- 32 books remain.\n\nProblem: Five people each have four coins.\nSentence: 5 times 4 is 20 coins.\nClaims:\n- 5 times 4 is 20 coins.\n\n'''


def model_atoms(model, tok, question: str, sentence: str, device: str,
                max_atoms: int, new_tokens: int):
    import torch
    prompt=(DECOMP_DEMOS + f'Problem: {question}\nSentence: {sentence}\nClaims:\n-')
    inp=tok(prompt,return_tensors='pt',add_special_tokens=False).input_ids.to(device)
    with torch.inference_mode():
        ids=model.generate(inp,max_new_tokens=new_tokens,do_sample=False,
                           eos_token_id=tok.eos_token_id,pad_token_id=tok.eos_token_id)
    result='- '+tok.decode(ids[0,inp.shape[1]:],skip_special_tokens=True)
    # Take only the first claim block; discard model's next example/question.
    result=re.split(r'(?im)^\s*(?:Problem|Sentence|Claims|Question)\s*:',result)[0]
    lines=[PREFIX.sub('',x.strip()).strip(' \t') for x in result.splitlines()]
    atoms=[]
    for line in lines:
        if not line: break
        if len(line)>260: break
        if line.lower().startswith(('correct','incorrect','explanation')): break
        if line not in atoms: atoms.append(line)
        if len(atoms)>=max_atoms: break
    # A basic fidelity check. Extraction errors are separately reported;
    # otherwise they could masquerade as improved verification.
    good=(bool(atoms) and faithful_numeric(sentence, atoms))
    if not good:
        return rule_atoms(sentence,max_atoms),'rules_fallback'
    return atoms,'model'


def summarize_decisions(checks):
    if not checks: return {'min_margin':0,'mean_margin':0,'first_flag':None,'flags':0,'score':0}
    first=next((i+1 for i,c in enumerate(checks) if c['decision']!='SUPPORTED'),None)
    margins=[c['support_margin'] for c in checks]
    return {'min_margin':round(min(margins),4),
            'mean_margin':round(sum(margins)/len(margins),4),
            'first_flag':first,
            'flags':sum(c['decision']!='SUPPORTED' for c in checks),
            'score':round(sum(margins)/len(margins),4)}


def evaluate_solution(model,tok,question,text,device,args):
    sents=sentences(text,args.max_sentences)
    records=[]
    for n,s in enumerate(sents,1):
        prior=sents[:n-1]
        sc=classify(model,tok,question,prior,s,device,args.max_history)
        if args.splitter=='model':
            claims,used=model_atoms(model,tok,question,s,device,
                                    args.max_atoms,args.split_tokens)
        else:
            claims,used=rule_atoms(s,args.max_atoms),'rules'
        checks=[classify(model,tok,question,prior,claim,device,args.max_history)
                for claim in claims]
        records.append({'sentence_number':n,'sentence':s,'sentence_judgment':sc,
                        'atoms':checks,'splitter_used':used})
        print(f'    Sentence {n}: {sc["decision"]:18s} p={sc["probabilities"]} {s[:105]}',flush=True)
        for a,check in enumerate(checks,1):
            print(f'      Claim {a}: {check["decision"]:18s} '
                  f'p={check["probabilities"]} '
                  f'orders_ok={check["label_order_agreement"]} '
                  f'{check["claim"][:120]}',flush=True)
    sentence_checks=[r['sentence_judgment'] for r in records]
    atom_checks=[r for record in records for r in record['atoms']]
    return {'sentence':summarize_decisions(sentence_checks),
            'atomic':summarize_decisions(atom_checks),
            'decomposition':[{'number':r['sentence_number'],
                              'source':r['sentence'],
                              'atoms':[a['claim'] for a in r['atoms']],
                              'method':r['splitter_used']} for r in records],
            'full_checks':records}


def report(all_results):
    if not all_results: return
    print('\n=== PAIRWISE PILOT (correct candidate A vs wrong B; labels NOT shown to verifier) ===')
    baseline = [r.get('baseline_margin') for r in all_results]
    if all(v is not None for v in baseline):
        w = sum(v>1e-6 for v in baseline)
        t = sum(abs(v)<=1e-6 for v in baseline)
        print(f'Original Qwen mean-logprob pair ranking: {(w+.5*t)/len(baseline):.1%}')
    for mode in ('sentence','atomic'):
        diffs=[r['A'][mode]['score']-r['B'][mode]['score'] for r in all_results]
        wins=sum(x>1e-6 for x in diffs)
        ties=sum(abs(x)<=1e-6 for x in diffs)
        false_rejections=sum(r['A'][mode]['flags']>0 for r in all_results)
        missed_errors=sum(r['B'][mode]['flags']==0 for r in all_results)
        print(f'{mode:10s} pair-ranking={(wins+.5*ties)/len(diffs):.1%} '
              f'| correct solutions flagged={false_rejections}/{len(diffs)} '
              f'| wrong solutions with no flags={missed_errors}/{len(diffs)}')
    print('CAUTION: whole-solution gold labels do not locate the first incorrect claim;')
    print('this does NOT establish claim-level precision or first-error accuracy.')
    print('To establish those, manually annotate first-error locations without showing')
    print('them to the model. More claims also means more opportunities to flag.')


def self_test():
    s='Twenty percent of 40 is 8, so 32 books remain.'
    assert rule_atoms(s,3)==['Twenty percent of 40 is 8','32 books remain']
    assert faithful_numeric(s,['Twenty percent of 40 is 8.','32 books remain.'])
    assert not faithful_numeric(s,['Twenty percent of 40 is 10.'])
    z='To calculate: 0.75 * 300 = 225.\nFinal answer: 225\n\nQuestion: NEW'
    assert sentences(z,8)==['To calculate: 0.75 * 300 = 225.']
    assert len(rule_atoms('He has 40 cars.',3))==1
    assert summarize_decisions([])['first_flag'] is None
    print('PASS: parsing, basic splitting, numeric fidelity, summary logic.')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',default='qwen_quick_results.json')
    ap.add_argument('--output',default='qwen_atomic_claim_results.json')
    ap.add_argument('--model',default='Qwen/Qwen2.5-0.5B')
    ap.add_argument('--pairs',type=int,default=2,help='Start with 2; 0 means all cached pairs')
    ap.add_argument('--phase',default='half',choices=('half','prefinal'))
    ap.add_argument('--splitter',default='model',choices=('model','rules'))
    ap.add_argument('--max-sentences',type=int,default=7)
    ap.add_argument('--max-atoms',type=int,default=3)
    ap.add_argument('--split-tokens',type=int,default=80)
    ap.add_argument('--max-history',type=int,default=1000)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    if args.self_test: return self_test()
    pairs=read_pairs(args.input,args.pairs,args.phase)
    if not pairs: raise SystemExit('No matching cached pairs in '+args.input)
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.set_num_threads(args.threads)
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    if device=='cuda' and not torch.cuda.is_available(): raise SystemExit('No CUDA GPU detected')
    print(f'Loading frozen {args.model} on {device}; {len(pairs)} cached pairs')
    tok=AutoTokenizer.from_pretrained(args.model)
    model=AutoModelForCausalLM.from_pretrained(
        args.model,dtype=torch.float16 if device=='cuda' else torch.float32
    ).to(device).eval()
    model.requires_grad_(False)
    out=[]
    path=Path(args.output)
    # Always save incrementally, allowing inspection even after interruption.
    for i,row in enumerate(pairs,1):
        print(f'\n[{i}/{len(pairs)}] {row["question"]}',flush=True)
        record={'qid':row['qid'],'question':row['question'],
                'baseline_margin':row.get('margins',{}).get('Qwen_mean_logprob'),
                'A':None,'B':None,
                'evaluation_only':{'A_correct':True,'B_correct':False}}
        for label,key in [('A','correct_text'),('B','incorrect_text')]:
            print(f'  Candidate {label} ({"correct" if label=="A" else "wrong"} for evaluation only):',flush=True)
            record[label]=evaluate_solution(model,tok,row['question'],row[key],device,args)
        out.append(record)
        path.write_text(json.dumps({'config':vars(args),'items':out},indent=2),encoding='utf-8')
        report(out)
    print(f'\nSaved full diagnostics: {path}')

if __name__=='__main__': main()
