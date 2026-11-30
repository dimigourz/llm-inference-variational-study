#!/usr/bin/env python3
"""Frozen Qwen GSM8K evaluation: ordinary answers vs model-generated equation graphs.

No gold answer, previous answer, or manual variable schema is shown in prompts.
Question selection is deterministic. Gold is consulted ONLY after all predictions
and model calls for a question are complete. This is exploratory, not a claim of
novel inference, benchmark independence from pretraining, or DFT efficacy.

Requires the previously provided qwen_graph_safe_benchmark.py in this folder:
  numpy scipy torch transformers datasets

Run:
  python qwen_gsm8k_graph_benchmark.py --self-test
  python qwen_gsm8k_graph_benchmark.py --model Qwen/Qwen2.5-1.5B --questions 5 --start 0 --show-details
  python qwen_gsm8k_graph_benchmark.py --model Qwen/Qwen2.5-1.5B --questions 50 --start 5 --output gsm8k_50.json

The program executes a generated equation DAG exactly when possible, and
separately evaluates affine pooled graphs with LS/Huber/DFT/Fourier methods.
DAG execution is the proper ordinary program-execution baseline; spectral
estimation is *not* credited when execution alone explains an improvement.
"""
from __future__ import annotations
import argparse
import ast
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

from qwen_graph_safe_benchmark import (
    parse_affine_equations, graph_from_equations, solve_single_graph,
    solve_weighted, huber_fit, dft_fit, spectral_interaction
)

# GSM8K reference answers have a line '#### <number>'.
REFERENCE_RE = re.compile(r'(?m)^####\s*(-?\$?[\d,]+(?:\.\d+)?)\s*$')
NUM_RE = re.compile(r'[-+]?\$?\s*\d[\d,]*(?:\.\d+)?')
FINAL_RE = re.compile(r'(?im)^\s*(?:Final\s+answer|Answer)\s*:\s*([^\n]*)')
VARS_RE = re.compile(r'(?im)^\s*(?:VARS|VARIABLES)\s*:\s*(.*)$')
END_RE = re.compile(r'(?im)^\s*END\s*$')
EQ_SECTION_RE = re.compile(r'(?im)^\s*(?:EQUATIONS?|RELATIONSHIPS?)\s*:\s*')
VAR_NAME_RE = re.compile(r'^[A-WY-Z]$|^X$')
# 'X' is always the answer. Generic names E, I, etc. are allowed.
IDENT_RE = re.compile(r'\b[A-Z]\b')


def num_value(s):
    m = NUM_RE.search(s)
    if not m: return None
    try:
        val = float(m.group().replace('$', '').replace(',', '').replace(' ', ''))
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def get_gold(answer):
    m = REFERENCE_RE.search(answer)
    return num_value(m.group(1)) if m else None


def cut_answer(text):
    # Base Qwen often generates another unrelated question after the answer.
    # Ignore anything after its FIRST numeric final-answer line.
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if re.match(r'\s*(?:Final\s+answer|Answer)\s*:', line, flags=re.I):
            return '\n'.join(lines[:i+1])
    return re.split(r'(?im)^\s*(?:Question|Problem)\s*:', text)[0]


def parse_answer(text):
    cut = cut_answer(text)
    match = FINAL_RE.search(cut)
    return num_value(match.group(1)) if match else None


def cut_graph(raw):
    # Avoid leaking unrelated next problems; restrict to first equation section.
    text = raw.split('\n\nQuestion:')[0]
    m = END_RE.search(text)
    if m: text = text[:m.start()]
    # If model restarts a prompt, discard the trailing unrelated examples.
    text = re.split(r'(?im)^\s*(?:Question|Problem|Example\s+question)\s*:', text)[0]
    return text


def normalize_equations(raw, max_lines=20):
    """Extract candidate equations (not prose). No semantic validity implied."""
    text = cut_graph(raw)
    m = EQ_SECTION_RE.search(text)
    if m: text = text[m.end():]
    result = []
    for line in re.split(r'[\n;]', text)[:max_lines]:
        line = line.strip().strip('`')
        line = re.sub(r'^\s*(?:\d+[.):]\s*|[-*]\s*)', '', line)
        line = line.replace('×', '*').replace('÷', '/').replace('−', '-').replace('$', '')
        line = re.sub(r'(\d+(?:\.\d+)?)\s*%', lambda m: '(%g)' % (float(m.group(1))/100), line)
        # e.g. 2A, AB, A(B+2), 2(3)
        line = re.sub(r'(?<=\d)(?=[A-Z])', '*', line)
        line = re.sub(r'(?<=[A-Z])(?=[A-Z])', '*', line)
        line = re.sub(r'(?<=[A-Z0-9])\s*(?=\()', '*', line)
        line = line.strip(' .,')
        if len(line) > 120 or line.count('=') != 1: continue
        try:
            left, right = line.split('=', 1)
            ast.parse(left.strip(), mode='eval')
            ast.parse(right.strip(), mode='eval')
        except SyntaxError:
            continue
        # Only candidate equations with uppercase variables; none from prose.
        if not IDENT_RE.findall(line): continue
        result.append(line)
    return result


def derive_variable_names(lines):
    names = set()
    for line in lines:
        try:
            a,b = line.split('=', 1)
            for side in (a,b):
                node = ast.parse(side.strip(),mode='eval')
                for part in ast.walk(node):
                    if isinstance(part,ast.Name) and re.fullmatch(r'[A-Z]',part.id):
                        names.add(part.id)
        except (SyntaxError, ValueError):
            continue
    return sorted(names - {'X'}) + (['X'] if 'X' in names else [])


def safe_eval_ast(node, env):
    """Exactly execute safe arithmetic; rejects functions, variables not anchored,
    huge powers, factorials, logical operations, etc. Never uses eval()."""
    if isinstance(node, ast.Expression): return safe_eval_ast(node.body, env)
    if isinstance(node, ast.Constant) and type(node.value) in (int,float):
        return float(node.value)
    if isinstance(node, ast.Name) and re.fullmatch(r'[A-Z]', node.id):
        if node.id not in env: raise KeyError(node.id)
        return float(env[node.id])
    if isinstance(node, ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
        v = safe_eval_ast(node.operand,env)
        return v if isinstance(node.op,ast.UAdd) else -v
    if isinstance(node,ast.BinOp):
        a,b=safe_eval_ast(node.left,env),safe_eval_ast(node.right,env)
        if isinstance(node.op,ast.Add): result=a+b
        elif isinstance(node.op,ast.Sub): result=a-b
        elif isinstance(node.op,ast.Mult): result=a*b
        elif isinstance(node.op,ast.Div):
            if abs(b)<1e-12: raise ValueError('division by zero')
            result=a/b
        elif isinstance(node.op,ast.Pow):
            if abs(b)>6 or abs(a)>1e5: raise ValueError('unsafe exponent')
            result=a**b
        else: raise ValueError('unsupported op')
        if isinstance(result,complex) or not math.isfinite(result) or abs(result)>1e10:
            raise ValueError('numeric overflow')
        return float(result)
    raise ValueError('unsafe syntax')


def dag_execute(lines):
    """Execute model-produced definitions via topological evaluation.
    A complete single-variable chain is an arithmetic program, not a proof
    that it faithfully expresses the natural-language question.
    """
    definitions={}; syntax_rejections=[]
    for line in lines:
        lhs,rhs = [x.strip() for x in line.split('=',1)]
        if not re.fullmatch(r'[A-Z]',lhs): continue
        try:
            node = ast.parse(rhs,mode='eval')
            if lhs in definitions and ast.dump(definitions[lhs]) != ast.dump(node):
                return {'status':'duplicate-conflict','answer':None,'values':{}}
            definitions[lhs]=node
        except SyntaxError:
            syntax_rejections.append(line)
    if 'X' not in definitions:
        return {'status':'no-X-equation','answer':None,'values':{}}
    # Never treat model's bare numeric answer as a recovered equation.
    if not any(isinstance(n,ast.Name) for n in ast.walk(definitions['X'])):
        return {'status':'direct-final-answer-not-execution','answer':None,'values':{}}
    known={}
    for _ in range(len(definitions)+1):
        progressed=False
        for var,node in definitions.items():
            if var in known: continue
            try:
                known[var]=safe_eval_ast(node,known);progressed=True
            except KeyError:
                pass
            except (ValueError,ZeroDivisionError,OverflowError):
                return {'status':'invalid-expression','answer':None,'values':known}
        if not progressed: break
    if 'X' not in known:
        return {'status':'unresolved-dependency','answer':None,'values':known}
    # Reject numerical chain with no independently anchored variable.
    if len(known)<2:
        return {'status':'no-intermediate-values','answer':None,'values':known}
    return {'status':'solved','answer':known['X'],'values':known}


def graph_key(lines):
    # Canonicalized syntax, not independent evidence; equivalent-but-different
    # syntax may be counted as distinct, so consensus is only an exploratory rule.
    result=[]
    for line in lines:
        lhs,rhs=[t.strip() for t in line.split('=',1)]
        try:
            result.append((ast.dump(ast.parse(lhs,mode='eval'),include_attributes=False),
                           ast.dump(ast.parse(rhs,mode='eval'),include_attributes=False)))
        except SyntaxError: pass
    return tuple(sorted(set(result)))


def affine_graph(lines):
    vars_=derive_variable_names(lines)
    if 'X' not in vars_ or len(vars_)>14:
        return {'status':'bad-variables','rank':0,'nvars':len(vars_),
                'answer':None,'equations':0},None,None
    parsed=parse_affine_equations('\n'.join(lines)+'\nEND',vars_)
    if not parsed:
        return {'status':'no-affine-equations','rank':0,'nvars':len(vars_),
                'answer':None,'equations':0},None,None
    result=solve_single_graph(parsed,vars_)
    result['equations']=len(parsed)
    return result,parsed,vars_


def pooled_solvers(all_lines, *, iters=12):
    """Diagnostics only: never used to select final output.
    Pooled equations can be semantically contradictory and yield nonsense.
    """
    vars_=derive_variable_names(all_lines)
    if 'X' not in vars_ or len(vars_)>12:
        return {'status':'bad-variables'}
    rows=parse_affine_equations('\n'.join(all_lines)+'\nEND',vars_)
    prob,uniq=graph_from_equations(rows,vars_)
    if prob is None or np.linalg.matrix_rank(prob['A'])<len(vars_) or len(uniq)<len(vars_)+1:
        return {'status':'underdetermined-or-no-redundancy',
                'rows':len(uniq),'rank':0 if prob is None else int(np.linalg.matrix_rank(prob['A']))}
    idx=vars_.index('X')
    result={'status':'pooled-semantic-unverified','rows':len(uniq),'vars':vars_}
    sigma=.3;ridge=1e-4
    for name,fn in [
        ('LS',lambda:solve_weighted(prob,np.ones(len(uniq))/sigma**2,ridge,0)[0]),
        ('Huber',lambda:huber_fit(prob,sigma,ridge,0)[0]),
    ]:
        try: result[name]=float(fn()[idx])
        except Exception as ex:result[name+'_error']=str(ex)
    try:
        h=huber_fit(prob,sigma,ridge,0)[0]
        params={'sigma':sigma,'sigma_bad':3.,'pi':.8,'ridge':ridge,
                'smooth':0,'iters':iters,'init':h}
        result['independent_DFT']=float(dft_fit(prob,**params,kappa=0)['x'][idx])
        result['collective_DFT']=float(dft_fit(prob,**params,kappa=1.5)['x'][idx])
        from scipy.linalg import eigh
        Lspec=spectral_interaction(prob['Lc'],.35)
        _,U=eigh(prob['Lx'])
        result['spectral_DFT']=float(dft_fit({**prob,'Lc':Lspec},**params,
                                                kappa=1.5,mode='spectral',ft=U)['x'][idx])
    except Exception as ex:
        result['DFT_error']=str(ex)
    return result


BASE_PROMPT = (
    'Solve the following problem. Use short calculations and finish with '
    '"Final answer: <number>" on its own line.\n'
    'Question: Lucia had 9 stickers and gave 4 away. How many remain?\n'
    'Solution:\nShe has 9 - 4 = 5 stickers.\nFinal answer: 5\n\n'
    'Question: 5 boxes contain 6 pens each. How many pens are there?\n'
    'Solution:\n5 * 6 = 30 pens.\nFinal answer: 30\n\n'
    'Question: {question}\nSolution:\n'
)

GRAPH_EXAMPLES = (
    'Represent the word problem as a small system of mathematical equations. '
    'Invent your OWN one-letter uppercase variable names A to W for intermediate quantities. '
    'Reserve X for the FINAL quantity requested in the question. '
    'Write a VARIABLES line with the meaning of each variable; then EQUATIONS. '
    'Use one assignment per line, explicit * for multiplication, and finish with END. '
    'Do NOT calculate a numerical final answer directly: define X from intermediate quantities.\n'
    'Question: A shop has 7 apples, receives 4 more, then sells 3. How many remain?\n'
    'VARIABLES: A=initial apples; B=apples received; C=apples sold; X=remaining apples\n'
    'EQUATIONS:\nA=7\nB=4\nC=3\nX=A+B-C\nEND\n\n'
    'Question: A train travels 90 kilometers in 3 hours. How far in 5 hours?\n'
    'VARIABLES: D=old distance; H=old hours; T=new hours; V=speed; X=new distance\n'
    'EQUATIONS:\nD=90\nH=3\nT=5\nV=D/H\nX=V*T\nEND\n\n'
)
GRAPH_FLAVORS=[
    'First extract given quantities, then relationships. Do not evaluate X.',
    'Express the dependencies using intermediate quantities; use the original question only.',
    'Use balance or proportionality relations, and define X in terms of intermediate quantities.',
    'Construct the smallest arithmetic program describing what the question asks.',
]


def extract_schema(raw):
    """Extract a shared VARIABLE schema generated by Qwen itself.
    This is NOT manual scaffolding. Any semantic mistake in the schema will be
    correlated across graph prompts and must not be confused with truth.
    """
    text=cut_graph(raw)
    start=VARS_RE.search(text)
    # The generation prompt ends with 'VARIABLES:', so its completion normally
    # begins with the content of that field, not the header itself.
    end=EQ_SECTION_RE.search(text,start.end() if start else 0)
    if not end:return None
    block=text[start.start() if start else 0:end.start()]
    if start:
        block=re.sub(r'(?im)^\s*(?:VARS|VARIABLES)\s*:\s*','',block,count=1)
    pairs=[]
    for chunk in re.split(r'[\n;]',block):
        m=re.match(r'^\s*([A-Z])\s*=\s*([^=;\n]+?)\s*$',chunk)
        if not m:continue
        name,desc=m.group(1),m.group(2).strip()
        if len(desc)<3 or len(desc)>90:continue
        if name not in dict(pairs):pairs.append((name,desc))
    if len(pairs)<2 or len(pairs)>14 or 'X' not in dict(pairs):
        return None
    return pairs


def graph_prompt(question,style,schema=None):
    stem=(GRAPH_EXAMPLES+GRAPH_FLAVORS[style%len(GRAPH_FLAVORS)]+'\nQuestion: '+question+'\n')
    if schema is None:
        return stem+'VARIABLES:\n'
    desc='; '.join(name+'='+meaning for name,meaning in schema)
    return stem+'Use exactly these model-generated variables, without adding or renaming any.\n'+ 'VARIABLES: '+desc+'\nEQUATIONS:\n'


def dataset_records(args):
    if args.jsonl:
        rows=[]
        with open(args.jsonl,encoding='utf-8') as fh:
            for line in fh:
                row=json.loads(line)
                if 'question' in row and 'answer' in row: rows.append(row)
    else:
        try:
            from datasets import load_dataset
        except ImportError as ex:
            raise SystemExit('Install: pip install datasets; or supply --jsonl GSM8K-test.jsonl') from ex
        print('Reading GSM8K TEST split from Hugging Face (download required on first run)...',flush=True)
        ds=load_dataset('openai/gsm8k','main',split='test')
        rows=[{'question':r['question'],'answer':r['answer']} for r in ds]
    # In this thread four problems have already been explored. Exclude if present
    # (not necessarily present in the GSM8K test set).
    known=('brenda invested $300','charmaine will be 16','joe has twice as many cars',
           'there are 6 students playing tennis')
    pool=[(i,r) for i,r in enumerate(rows) if get_gold(str(r['answer'])) is not None
          and not any(k in r['question'].lower() for k in known)]
    rng=random.Random(args.selection_seed)
    rng.shuffle(pool)
    if args.start+args.questions>len(pool):
        raise SystemExit(f'Requested rows {args.start}:{args.start+args.questions}, pool only has {len(pool)}')
    return pool[args.start:args.start+args.questions],len(pool)


def is_correct(pred,gold):
    if pred is None: return False
    return math.isclose(float(pred),float(gold),rel_tol=1e-8,abs_tol=0.1)


def vote(values):
    """Sample-frequency vote. For all-unique tie use FIRST sample, no oracle."""
    kept=[x for x in values if x is not None]
    if not kept: return None
    buckets=Counter(round(x,2) for x in kept)
    mx=max(buckets.values())
    tied={key for key,count in buckets.items() if count==mx}
    return next(x for x in kept if round(x,2) in tied)


def select_graph_values(graphs,baseline,threshold=.01):
    usable=[]
    seen={}
    for g in graphs:
        result=g['dag']
        if result['answer'] is None and g['affine']['status']=='solved':
            answer=g['affine']['answer']
        else: answer=result['answer']
        if answer is None:continue
        usable.append(float(answer))
        seen.setdefault(g['key'],float(answer))
    first=usable[0] if usable else None
    distinct=list(seen.values())
    # High-precision but low-coverage rule: requires at least 2 distinct
    # equation programs with mutually agreeing answers; this remains vulnerable
    # to correlated wrong semantics.
    consensus=None
    if len(distinct)>=2 and (max(distinct)-min(distinct) <= threshold):
        consensus=float(np.median(distinct))
    return {'first_graph':first,'graph_median':float(np.median(usable)) if usable else None,
            'distinct_graphs':len(distinct),'complete_graphs':len(usable),
            'consensus':consensus,'safe_fallback':baseline if consensus is None else consensus}


def run(args):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, StoppingCriteria, StoppingCriteriaList
    selected,pool_size=dataset_records(args)
    print(f'Selected {len(selected)} deterministic GSM8K test items from pool {pool_size}; '
          f'start={args.start}, selection_seed={args.selection_seed}',flush=True)
    torch.set_num_threads(args.threads)
    device='cuda' if args.device=='auto' and torch.cuda.is_available() else (
        'cpu' if args.device=='auto' else args.device)
    if device=='cuda' and not torch.cuda.is_available(): raise SystemExit('CUDA unavailable')
    print(f'Loading frozen {args.model} on {device}',flush=True)
    tok=AutoTokenizer.from_pretrained(args.model)
    model=AutoModelForCausalLM.from_pretrained(args.model,
              dtype=torch.float16 if device=='cuda' else torch.float32).to(device).eval()
    model.requires_grad_(False)

    class StopFirstMarker(StoppingCriteria):
        def __init__(self,prefix_len,graph):
            self.prefix_len=prefix_len; self.graph=graph
        def __call__(self,input_ids,scores,**kwargs):
            # Only inspect recently generated tokens for performance.
            part=tok.decode(input_ids[0,max(self.prefix_len,input_ids.shape[1]-48):],
                            skip_special_tokens=True)
            if self.graph: return bool(END_RE.search(part))
            # Wait for a newline AFTER the full numeric answer. Stopping at
            # the first digit can truncate answers like 1,234 into 1.
            return bool(re.search(r'(?im)^[ \t]*Final[ \t]+answer[ \t]*:[ \t]*[-+]?\$?[ \t]*\d[^\n]*\n',part))

    def generate(prompt,*,qidx,kind,k,cap,sample):
        inp=tok(prompt,return_tensors='pt',add_special_tokens=False).input_ids.to(device)
        if sample:
            seed=args.model_seed+qidx*1000+(1 if kind=='graph' else 100)+k
            torch.manual_seed(seed)
            if device=='cuda': torch.cuda.manual_seed_all(seed)
        options={'max_new_tokens':cap,'do_sample':sample,'pad_token_id':tok.eos_token_id,
                 'use_cache':True,'stopping_criteria':StoppingCriteriaList([
                   StopFirstMarker(inp.shape[1],kind=='graph')])}
        if sample:options.update({'temperature':.8,'top_p':.95})
        begin=time.perf_counter()
        with torch.inference_mode():output=model.generate(inp,**options)
        new=output[0,inp.shape[1]:]
        raw=tok.decode(new,skip_special_tokens=True)
        meta={'prompt_tokens':int(inp.shape[1]),'generated_tokens':int(new.shape[0]),
              'elapsed_s':round(time.perf_counter()-begin,2)}
        return raw,meta

    all_results=[]
    save_to=Path(args.output)
    previous={}
    if args.resume and save_to.exists():
        existing=json.loads(save_to.read_text(encoding='utf-8'))
        old=existing.get('settings',{})
        for key in ('model','selection_seed','model_seed','graphs','vote_extra','start','questions','max_answer_tokens','max_graph_tokens','pooled'):
            if old.get(key)!=getattr(args,key):
                raise SystemExit(f'Cannot resume: setting {key} changed from {old.get(key)} to {getattr(args,key)}')
        previous={int(r['dataset_index']):r for r in existing.get('items',[])}
        print(f'Resuming from {len(previous)} completed questions in {save_to}',flush=True)
    for j,(source_index,row) in enumerate(selected):
        if source_index in previous:
            all_results.append(previous[source_index]);
            print(f'[{j+1}/{len(selected)}] cached GSM8K test row {source_index}',flush=True)
            continue
        q=row['question'];gold=get_gold(row['answer'])
        print(f'\n[{j+1}/{len(selected)}] GSM8K test row {source_index}: {q[:150]}',flush=True)
        b_raw,b_meta=generate(BASE_PROMPT.format(question=q),qidx=source_index,
                              kind='answer',k=0,cap=args.max_answer_tokens,sample=False)
        b_answer=parse_answer(b_raw)
        print(f'  baseline={b_answer} (gold used only after inference)',flush=True)
        graph_data=[];all_eqs=[];shared_schema=None;aligned_lines=[]
        for k in range(args.graphs):
            raw,meta=generate(graph_prompt(q,k,schema=shared_schema if k>0 else None),
                              qidx=source_index,kind='graph',k=k,
                              cap=args.max_graph_tokens,sample=k>0)
            equations=normalize_equations(raw)
            if k==0:
                shared_schema=extract_schema(raw)
            # For pooled DFT, a common symbol dictionary is mandatory. The
            # first graph creates it automatically; later prompts reuse it.
            # Graphs that introduce out-of-schema names are excluded from pool.
            names=set(derive_variable_names(equations))
            aligned=shared_schema is not None and names.issubset({v for v,_ in shared_schema})
            if aligned: aligned_lines.extend(equations)
            dag=dag_execute(equations)
            affine,parsed,vars_=affine_graph(equations)
            key=graph_key(equations)
            gr={'raw':raw,'equations':equations,'dag':dag,'affine':affine,'variables':vars_,
                'meta':meta,'key':key,'attempt':k+1,'aligned_schema':aligned}
            graph_data.append(gr);all_eqs.extend(equations)
            print(f'  graph {k+1}: equations={len(equations)} DAG={dag["answer"]} '
                  f'({dag["status"]}) affine={affine["answer"]} ({affine["status"]})',flush=True)
            if args.show_details:
                print('    RAW:',repr(raw[:450]),flush=True)
                for ln in equations:print('    ',ln,flush=True)
        selected_values=select_graph_values(graph_data,b_answer,threshold=args.consensus_tol)
        if not args.pooled:
            pooled={'status':'disabled'}
        elif shared_schema is None:
            pooled={'status':'no-model-generated-common-variable-schema'}
        elif not aligned_lines:
            pooled={'status':'no-aligned-equations'}
        else:
            pooled=pooled_solvers(aligned_lines,iters=args.dft_iters)
        extras=[]
        for k in range(args.vote_extra):
            a_raw,meta=generate(BASE_PROMPT.format(question=q),qidx=source_index,
                                kind='answer',k=k+1,cap=args.max_answer_tokens,sample=True)
            extras.append({'answer':parse_answer(a_raw),'raw':a_raw,'meta':meta})
        votes=vote([b_answer]+[e['answer'] for e in extras])
        predictions={'baseline':b_answer,
                     'best_of_graph_first':selected_values['first_graph'],
                     'graph_median_diagnostic':selected_values['graph_median'],
                     'consensus_fallback':selected_values['safe_fallback'],
                     'vote_same_number_of_extra_calls':votes}
        for name in ('LS','Huber','independent_DFT','collective_DFT','spectral_DFT'):
            predictions['pooled_'+name+'_diagnostic']=pooled.get(name)
        score={key:is_correct(val,gold) for key,val in predictions.items()}
        print('  EVAL gold=',gold,'|', ' '.join(f'{name}={predictions[name]}' for name in
              ('baseline','best_of_graph_first','consensus_fallback','vote_same_number_of_extra_calls')),
              flush=True)
        if pooled.get('status')=='pooled-semantic-unverified':
            print('  pooled diagnostic:',{k:pooled.get(k) for k in ('LS','independent_DFT','collective_DFT','spectral_DFT')},flush=True)
        record={'dataset':'openai/gsm8k test','dataset_index':source_index,'question':q,
                'gold_evaluation_only':gold,'baseline_raw':b_raw,'baseline_meta':b_meta,
                'graphs':[{a:b for a,b in g.items() if a!='key'} for g in graph_data],
                'shared_model_generated_schema':shared_schema,
                'graph_selection':selected_values,'pooled_diagnostic':pooled,
                'extra_answers':extras,'predictions':predictions,'correct':score}
        all_results.append(record)
        save_to.write_text(json.dumps({'settings':vars(args),'items':all_results},indent=2),encoding='utf-8')
        print(f'  saved checkpoint: {save_to}',flush=True)

    n=len(all_results)
    print('\n========= FROZEN QWEN GSM8K GRAPH BENCHMARK =========',flush=True)
    keys=list(all_results[0]['predictions'])
    for method in keys:
        covered=sum(r['predictions'][method] is not None for r in all_results)
        correct=sum(r['correct'][method] for r in all_results)
        fixed=sum(not r['correct']['baseline'] and r['correct'][method] for r in all_results)
        damaged=sum(r['correct']['baseline'] and not r['correct'][method] for r in all_results)
        print(f'{method:37s} {correct:3d}/{n}  ({100*correct/n:5.1f}%) '
              f'coverage={covered}/{n} fixes={fixed} damaged={damaged}',flush=True)
    total_times={}
    for r in all_results:
        kinds={'baseline':[r['baseline_meta']],
               'graphs':[g['meta'] for g in r['graphs']],
               'extra_answers':[e['meta'] for e in r['extra_answers']]}
        for kind,metas in kinds.items():
            record=total_times.setdefault(kind,{'calls':0,'prompt_tokens':0,'generated_tokens':0,'elapsed_s':0})
            for meta in metas:
                record['calls']+=1
                for field in ('prompt_tokens','generated_tokens','elapsed_s'):record[field]+=meta[field]
    print('Compute usage (not equal-token matched):',total_times,flush=True)
    print('Important: a solvable graph can misrepresent the question. '
          'DFT/Fourier pooled answers are diagnostics, not a validated correction rule.',flush=True)
    print('Saved:',save_to.resolve(),flush=True)


def self_test():
    assert get_gold('text\n#### 1,234') == 1234
    assert parse_answer('stuff\nFinal answer: $1,234\n\nQuestion: New')==1234
    assert parse_answer('Final answer: 8\nQuestion: Wrong\nFinal answer: 999')==8
    lines=normalize_equations('VARIABLES: A=principal; B=interest; X=total\nEQUATIONS:\nA=300\nB=A*0.75*3\nX=A+B\nEND\nQuestion: irrelevant')
    assert lines==['A=300','B=A*0.75*3','X=A+B'],lines
    result=dag_execute(lines)
    assert result['status']=='solved' and abs(result['answer']-975)<1e-8,result
    lines=normalize_equations('EQUATIONS:\nF=16\nA=F-12\nX=A+4\nEND')
    assert abs(dag_execute(lines)['answer']-8)<1e-8
    lines=normalize_equations('EQUATIONS:\nR=20; J=2R; S=0.2J; M=2S; X=J-S-M\nEND')
    assert abs(dag_execute(lines)['answer']-16)<1e-8,lines
    wrong=normalize_equations('EQUATIONS:\nA=16\nF=12\nX=A+4\nEND')
    assert abs(dag_execute(wrong)['answer']-20)<1e-8
    assert dag_execute(['A=2','X=100'])['answer'] is None
    assert dag_execute(['A=2','A=3','X=A+1'])['answer'] is None
    assert len(derive_variable_names(lines))==5
    raw='VARIABLES: A=current age; F=age 12 years from now; X=age 4 years from now\nEQUATIONS:\nF=16\nA=F-12\nX=A+4\nEND'
    assert extract_schema(raw)==[('A','current age'),('F','age 12 years from now'),('X','age 4 years from now')]
    assert extract_schema(raw.replace('VARIABLES: ','',1))==[('A','current age'),('F','age 12 years from now'),('X','age 4 years from now')]
    assert 'age 12 years from now' in graph_prompt('Who?',1,extract_schema(raw))
    assert extract_schema('EQUATIONS:\nA=5\nX=A+2\nEND') is None
    assert abs(affine_graph(['R=20','J=2*R','S=.2*J','M=2*S','X=J-S-M'])[0]['answer']-16)<1e-6
    # Distinct program consensus, and replicated identical program abstains.
    a={'dag':{'answer':975},'affine':{'answer':None,'status':'underdetermined'},'key':graph_key(['A=300','B=A*0.75*3','X=A+B'])}
    b={'dag':{'answer':975},'affine':{'answer':None,'status':'underdetermined'},'key':graph_key(['P=300','I=P*.75*3','X=P+I'])}
    assert select_graph_values([a,a],525)['consensus'] is None
    assert select_graph_values([a,b],525)['consensus']==975
    assert select_graph_values([a,a],525)['safe_fallback']==525
    assert vote([56,78,38])==56
    assert vote([525,975,975])==975
    print('PASS: GSM8K answer parsing, equation parsing, safe DAG execution, affine solver, '
          'shared schema handling, duplicate/conflicting rejection, conservative consensus, and voting.')


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--model',default='Qwen/Qwen2.5-1.5B')
    p.add_argument('--questions',type=int,default=5)
    p.add_argument('--start',type=int,default=0,help='Offset after seeded selection: use 5 for separate evaluation following the first five pilot questions')
    p.add_argument('--selection-seed',type=int,default=20261122)
    p.add_argument('--model-seed',type=int,default=73311)
    p.add_argument('--graphs',type=int,default=3)
    p.add_argument('--vote-extra',type=int,default=3,help='Extra ordinary generations, matching graph CALL count, not tokens')
    p.add_argument('--max-graph-tokens',type=int,default=180)
    p.add_argument('--max-answer-tokens',type=int,default=192)
    p.add_argument('--consensus-tol',type=float,default=.01)
    p.add_argument('--dft-iters',type=int,default=10)
    p.add_argument('--pooled',action='store_true',help='Run slow LS/Huber/DFT/Fourier pooled ablations (DIAGNOSTIC ONLY)')
    p.add_argument('--jsonl',default='',help='Offline alternative: local GSM8K test JSONL with question and answer fields')
    p.add_argument('--output',default='qwen_gsm8k_graph_results.json')
    p.add_argument('--resume',action='store_true',help='Continue an interrupted run from an existing output JSON file')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--device',choices=('auto','cuda','cpu'),default='auto')
    p.add_argument('--show-details',action='store_true')
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:
        self_test();return
    if args.questions<1 or args.start<0 or args.graphs<1 or args.vote_extra<0:
        p.error('Invalid questions/start/graphs/vote-extra')
    run(args)


if __name__=='__main__':main()
