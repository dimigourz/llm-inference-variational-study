#!/usr/bin/env python3
"""Question-constraint energy experiment for a FROZEN Qwen checkpoint.

This is an *honest* controlled experiment, not a universal correctness oracle.
The question is parsed by narrowly scoped, executable verifiers. If no verifier
applies, the question-constraint energy ABSTAINS (is zero). The verifier's own
answer is separately reported as a DIRECT BASELINE: if all gains come from the
verifier, they are not evidence for novel nonlocal/DFT reasoning.

Policies rank the SAME candidate trajectories. Gold labels are used only after
ranking to compute accuracy. A contrastive 'question sensitivity' proxy from the
previous experiment is optional and disabled by default because its edited
questions can leave inconsistent multiple-choice answers.

Requires next to this file:
  qwen_complete_trajectory_search_scoring_fixed.py
  qwen_sampled_direction_nonlocal_parser_fixed.py
  qwen_question_grounded_energy.py (only if --proxy-counterfactuals > 0)

Examples:
  python qwen_question_constraint_energy.py --self-test
  python qwen_question_constraint_energy.py --model Qwen/Qwen2.5-1.5B \\
      --questions 2 --guide-samples 6 --branches 3 --completions 2 \\
      --candidate-samples 6 --show-paths --output qwen_constraint_pilot.json

No Qwen checkpoint execution is claimed by the offline self-tests.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import numpy as np

import qwen_complete_trajectory_search_scoring_fixed as core
import qwen_sampled_direction_nonlocal_parser_fixed as sd

LABELS = 'ABCD'


@dataclass
class ConstraintResult:
    supported: bool
    kind: str
    reason: str
    option_scores: dict
    option_residuals: dict
    expected: Optional[str] = None


def abstain(why='No verified parser for this question'):
    return ConstraintResult(False, 'abstain', why, {k: 0. for k in LABELS},
                            {k: None for k in LABELS})


def make_result(kind, explanation, predicate, options, expected):
    """Score options from a question-derived condition, never from gold.

    The predicate returns True/False/None. None means no safe judgment; if any
    option is unknown, abstain for the entire question (avoid selective bias).
    """
    status = {k: predicate(options[k]) for k in LABELS}
    if any(x is None for x in status.values()):
        return abstain(f'{kind}: ambiguous or unrecognized option syntax')
    scores = {k: (0. if status[k] else -1.) for k in LABELS}
    if not any(status.values()) or all(status.values()):
        return abstain(f'{kind}: no discriminating constraint over options')
    return ConstraintResult(True, kind, explanation, scores,
                            {k: (0. if status[k] else 1.) for k in LABELS},
                            str(expected))


def amount_value(s):
    t = s.strip().replace(',', '').replace('$','').replace('£','')
    return float(t) if re.fullmatch(r'[+-]?\d+(?:\.\d+)?', t) else None


def simple_interest_constraint(item):
    q = item['question']
    if not re.search(r'\bsimple\s+interest\b', q, re.I):
        return None
    m = re.search(r'\binvests?\s+\$?([\d,]+(?:\.\d+)?)', q, re.I)
    years = re.search(r'\bafter\s+(\d+(?:\.\d+)?)\s+years?\b', q, re.I)
    if not m or not years or not re.search(r'\bper\s+year\b', q, re.I):
        return None
    r = None
    rate_match = re.search(r'\b(\d+)\s*/\s*(\d+)\s+(?:of\s+)?the\s+original', q, re.I)
    if rate_match and int(rate_match.group(2)) != 0:
        r = int(rate_match.group(1)) / int(rate_match.group(2))
    for phrase, frac in [('three-quarters',.75),('one-quarter',.25),
                         ('one-half',.5),('half',.5),('two-thirds',2/3),
                         ('one-third',1/3)]:
        if re.search(r'\b'+re.escape(phrase)+r'\b',q,re.I):
            r=frac;break
    # Accept a rate in percentage units only when explicitly per-year.
    percent = re.search(r'\b(\d+(?:\.\d+)?)\s*%\s+(?:of\s+the\s+original\s+amount\s+)?per\s+year\b',q,re.I)
    if percent:
        r = float(percent.group(1))/100.
    if r is None or not (0<=r<=10):
        return None
    ask_total = bool(re.search(r'\b(?:in\s+total|total\s+amount|altogether)\b', q,re.I))
    ask_interest = bool(re.search(r'\b(?:total\s+interest|interest\s+earned)\b', q, re.I))
    if ask_total == ask_interest:
        return None  # ambiguous requested quantity
    p=float(m.group(1).replace(',',''));t=float(years.group(1))
    expected = p*r*t + (p if ask_total else 0.)
    options = item['options']
    if any(amount_value(s) is None for s in options.values()):
        return abstain('simple_interest: option amounts not purely numeric')
    scale=max(1.,abs(expected))
    residuals={k:abs(amount_value(s)-expected)/scale for k,s in options.items()}
    good={k: math.isclose(amount_value(v),expected,rel_tol=1.e-9,abs_tol=1.e-7)
          for k,v in options.items()}
    if not any(good.values()) or all(good.values()):
        return abstain('simple_interest: no unique correct numerical option')
    return ConstraintResult(True,'simple_interest',
        f'From question: principal={p:g}, annual fraction={r:g}, years={t:g}, '
        f'requested={"total" if ask_total else "interest"}; expected={expected:g}. '
        'Deterministic symbolic arithmetic, NOT Qwen reasoning.',
        {k:0. if good[k] else -1. for k in LABELS},residuals,f'{expected:g}')


class UnsupportedCode(Exception):
    pass


def restricted_python_prints(source):
    """Execute ONLY a tiny, explicit AST language; never exec/eval user code.

    Supports integers/strings/lists, aliases, append, len, and print. All other
    syntax abstains. This preserves Python's list-aliasing semantics safely.
    """
    tree=ast.parse(source,mode='exec')
    env={}; output=[]
    if len(tree.body)>32:
        raise UnsupportedCode('Too many statements')
    def value(node):
        if isinstance(node,ast.Constant) and type(node.value) in (int,str,bool):
            return node.value
        if isinstance(node,ast.List) and len(node.elts)<=100:
            return [value(x) for x in node.elts]
        if isinstance(node,ast.Name) and node.id in env:
            return env[node.id]
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='len' and len(node.args)==1 and not node.keywords:
            v=value(node.args[0]);
            if type(v) not in (list,str):raise UnsupportedCode('len unsupported type')
            return len(v)
        raise UnsupportedCode(f'Expression not whitelisted: {type(node).__name__}')
    for stmt in tree.body:
        if (isinstance(stmt,ast.Assign) and len(stmt.targets)==1 and
            isinstance(stmt.targets[0],ast.Name)):
            env[stmt.targets[0].id]=value(stmt.value)
        elif isinstance(stmt,ast.Expr) and isinstance(stmt.value,ast.Call):
            call=stmt.value
            if isinstance(call.func,ast.Attribute) and call.func.attr=='append' and len(call.args)==1 and not call.keywords:
                container=value(call.func.value)
                if type(container) is not list:raise UnsupportedCode('append needs list')
                container.append(value(call.args[0]))
                if len(container)>100:raise UnsupportedCode('List too long')
            elif isinstance(call.func,ast.Name) and call.func.id=='print' and len(call.args)==1 and not call.keywords:
                output.append(str(value(call.args[0])))
            else:
                raise UnsupportedCode('Call not whitelisted')
        else:
            raise UnsupportedCode(f'Statement not whitelisted: {type(stmt).__name__}')
    if not output:raise UnsupportedCode('No print result')
    return '\n'.join(output)


def python_constraint(item):
    q=item['question']; m=re.search(r'\bIn\s+Python,\s+what\s+is\s+printed\?\s*\n',q,re.I)
    if not m:return None
    src=q[m.end():].strip()
    if not src:return None
    try: expected=restricted_python_prints(src)
    except (UnsupportedCode,SyntaxError,ValueError,TypeError,RecursionError) as e:
        return abstain(f'python: unsupported code ({str(e)[:100]})')
    return make_result('restricted_python',
        f'Safe restricted AST interpreter evaluates the question code to {expected!r}.',
        lambda opt: (opt.strip()==expected) if opt.strip() else None,
        item['options'],expected)


DAYS=('monday','tuesday','wednesday','thursday','friday','saturday','sunday')


def closed_day_constraint(item):
    q=item['question']
    clause = re.search(r'\bit\s+is\s+closed\s+([^.;\']+)',q,re.I)
    visit = re.search(r'\b(?:arrives?|visits?)\s+on\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b',q,re.I)
    if not clause or not visit or not re.search(r'\bcan\s+the\s+visitor\s+enter\b',q,re.I):
        return None
    closed={day for day in DAYS if re.search(r'\b'+day+r's?\b',clause.group(1),re.I)}
    day=visit.group(1).lower()
    if day not in closed:
        return abstain('closed_day: arrival is not on an explicitly closed day; opening hours not evaluated')
    def check(opt):
        s=opt.strip().lower()
        if re.search(r'\bno\b',s):return True
        if re.search(r'\byes\b',s):return False
        if 'only with' in s:return False
        return None
    return make_result('closed_day',f'Notice explicitly says closed on {day}.',check,
                       item['options'],'No entry')


def categorical_logic_constraint(item):
    q=item['question']
    m1=re.search(r'\bAll\s+(.+?)\s+are\s+(.+?)\.',q,re.I)
    m2=re.search(r'\bNo\s+(.+?)\s+are\s+(.+?)\.',q,re.I)
    if not m1 or not m2:return None
    lhs,mid=m1.group(1).strip().lower(),m1.group(2).strip().lower()
    mid2,rhs=m2.group(1).strip().lower(),m2.group(2).strip().lower()
    if mid!=mid2:return None
    inferred=f'no {lhs} are {rhs}'
    def check(opt):
        s=opt.strip().strip('. ').lower()
        if s==inferred:return True
        # Only sound if the other options are syntactically different claims;
        # for arbitrary paraphrases/extra valid conclusions, abstain.
        if re.fullmatch(r'(?:no|all|some)\s+.+',s):return False
        return None
    return make_result('categorical_syllogism',
        f'From all({lhs},{mid}) and disjoint({mid},{rhs}), infer disjoint({lhs},{rhs}).',
        check,item['options'],inferred)


def lemma(v):
    v=v.strip().lower()
    special={'tested':'test','testing':'test','packaged':'package','packaging':'package',
             'labelled':'label','labeled':'label','labelling':'label',
             'shipped':'ship','shipping':'ship','label':'label',
             'skip':'skip','package':'package','ship':'ship'}
    if v in special:return special[v]
    if v.endswith('ied'):return v[:-3]+'y'
    if v.endswith('ed'):return v[:-2]
    return v


def prerequisite_constraint(item):
    q=item['question']
    if not re.search(r'\bwhich\s+operation\s+can\s+happen\s+next\b',q,re.I):
        return None
    pairs=re.findall(r'\b([A-Za-z]+)\s+before\s+(?:it\s+can\s+be\s+)?([A-Za-z]+)',q,re.I)
    completion=re.search(r'\b([A-Za-z]+ing)\s+is\s+complete\s*;\s*nothing\s+else\s+has\s+been\s+done',q,re.I)
    if not pairs or not completion:return None
    done={lemma(completion.group(1))}
    prereq={}
    for a,b in pairs:prereq.setdefault(lemma(b),set()).add(lemma(a))
    ready={step for step,req in prereq.items() if req.issubset(done) and step not in done}
    if len(ready)!=1:return abstain('prerequisite: no unique ready step')
    expected=next(iter(ready))
    def check(opt):
        m=re.match(r'\s*([A-Za-z]+)\b',opt)
        if not m:return None
        return lemma(m.group(1))==expected
    return make_result('prerequisite',
        f'Parsed precedence edges {[(lemma(a),lemma(b)) for a,b in pairs]}; done={sorted(done)}; next={expected}.',
        check,item['options'],expected)


def ideal_gas_constraint(item):
    q=item['question'].lower()
    if not all(token in q for token in ('ideal gas','rigid','constant amount','temperature','pressure')):
        return None
    if 'kelvin' not in q and 'absolute temperature' not in q:return None
    if re.search(r'\btemperature[^.]*\bdoubles\b',q):ratio=2.
    elif re.search(r'\btemperature[^.]*\bhalves\b',q):ratio=.5
    else:return None
    # At fixed amount n and volume V: P = nRT/V. This is an external physical law.
    if math.isclose(ratio,2.):valid=re.compile(r'^it\s+doubles\.?$',re.I)
    elif math.isclose(ratio,.5):valid=re.compile(r'^it\s+(?:halves|becomes\s+half\s+as\s+large)\.?$',re.I)
    else:return None
    def check(opt):
        s=opt.strip()
        return bool(valid.fullmatch(s))
    return make_result('ideal_gas',
        f'External ideal-gas law with fixed n,V gives P_new/P_old={ratio:g}.',
        check,item['options'],f'{ratio:g} times initial pressure')


VERIFIERS=(simple_interest_constraint,python_constraint,closed_day_constraint,
           categorical_logic_constraint,prerequisite_constraint,ideal_gas_constraint)


def derive_constraints(item):
    """Use only question + printed options, never gold or trajectory labels."""
    if not isinstance(item.get('options'),dict) or set(item['options'])!=set(LABELS):
        return abstain('Requires A/B/C/D options')
    for fn in VERIFIERS:
        result=fn(item)
        if result is not None:
            return result
    return abstain()


def arithmetic_checks(text):
    """Optional diagnostic: check standalone NUMERICAL equalities, never algebra.

    Failure is counted only when we successfully extract a safe numeric equality.
    This does not establish that the chosen mathematical equation is relevant.
    """
    rx=re.compile(r'(?<![\w.])((?:\d+(?:\.\d+)?|\(\s*\d+\s*/\s*\d+\s*\))'
                  r'(?:\s*[+*/-]\s*(?:\d+(?:\.\d+)?|\(\s*\d+\s*/\s*\d+\s*\))){1,8})'
                  r'\s*=\s*\$?([\d,]+(?:\.\d+)?)')
    def ev(node):
        if isinstance(node,ast.Expression):return ev(node.body)
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):return float(node.value)
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
            x=ev(node.operand);return x if isinstance(node.op,ast.UAdd) else -x
        if isinstance(node,ast.BinOp) and isinstance(node.op,(ast.Add,ast.Sub,ast.Mult,ast.Div)):
            a,b=ev(node.left),ev(node.right)
            if isinstance(node.op,ast.Add):return a+b
            if isinstance(node.op,ast.Sub):return a-b
            if isinstance(node.op,ast.Mult):return a*b
            if abs(b)<1e-12:raise ValueError('division by zero')
            return a/b
        raise ValueError('unsupported arithmetic')
    outputs=[]
    for m in rx.finditer(text):
        try:
            value=ev(ast.parse(m.group(1),mode='eval'))
            stated=float(m.group(2).replace(',',''))
            if not all(map(math.isfinite,(value,stated))):continue
            bad=not math.isclose(value,stated,rel_tol=1e-6,abs_tol=1e-5)
            outputs.append(dict(expression=m.group(1),stated=stated,calculated=value,invalid=bad))
        except (SyntaxError,ValueError,OverflowError):
            continue
    return outputs


def optimize_policies(paths, features, direction, constraints, args, q_proxy=None, item_id=''):
    n=len(paths)
    if n==0:return {},{}
    a=core.score_z([f['answer_raw'] for f in features])
    ell=core.score_z([p['path_mean_logp'] for p in paths])
    d=core.score_z([sd.cos(f['delta_distribution'],direction) for f in features])
    j=sd.graph_interactions(paths,features)
    base=args.answer_weight*a+args.likelihood_weight*ell
    dn=base+args.direction_weight*d
    c_raw=np.array([constraints.option_scores[p['prediction']] for p in paths],float)
    c=core.score_z(c_raw) if constraints.supported else np.zeros(n)
    # Additional arithmetic check is only activated when a math verifier is available.
    audits=[arithmetic_checks(p['trajectory']) if constraints.kind=='simple_interest' else [] for p in paths]
    e_raw=np.array([-int(any(row['invalid'] for row in entries)) for entries in audits],float)
    e=core.score_z(e_raw) if constraints.kind=='simple_interest' else np.zeros(n)
    q=np.zeros(n) if q_proxy is None else np.asarray(q_proxy,float)
    if len(q)!=n:raise ValueError('Question proxy dimension mismatch')
    rng=np.random.default_rng(core.stable_seed(args.seed,item_id,'permute_constraints'))
    perm=rng.permutation(n)
    shuffled=c[perm]
    def run(name,b,kappa):
        # EXACT same paths, initializations and optimizer for each policy.
        return sd.policy_for(paths,b,j,args,f'{item_id}:same_starts',kappa=kappa,tau=0.)
    specs={
        'answer_likelihood': (base,0.),
        'direction_nonlocal': (dn,args.kappa),
        'question_proxy_only': (base+args.proxy_weight*q,0.),
        'constraint_only': (args.constraint_weight*c,0.),
        'answer_constraint': (base+args.constraint_weight*c,0.),
        'full_constraint': (dn+args.constraint_weight*c+args.arithmetic_weight*e,args.kappa),
        'full_proxy': (dn+args.proxy_weight*q,args.kappa),
        'full_both': (dn+args.constraint_weight*c+args.arithmetic_weight*e+args.proxy_weight*q,args.kappa),
        'shuffled_constraint': (dn+args.constraint_weight*shuffled+args.arithmetic_weight*e,args.kappa),
        'negative_constraint': (dn-args.constraint_weight*c+args.arithmetic_weight*e,args.kappa),
    }
    policies={name:run(name,b,k) for name,(b,k) in specs.items()}
    # Direct baseline: the verifier selects an answer BEFORE neural optimization.
    if constraints.supported:
        winners=[label for label,score in constraints.option_scores.items() if score==max(constraints.option_scores.values())]
        policies['direct_constraint_verifier']=dict(prediction=winners[0] if len(winners)==1 else None,
                                                    source='external_rule_solver')
    else:
        policies['direct_constraint_verifier']=dict(prediction=None,source='abstain')
    return policies,dict(answer_z=a.tolist(),direction_z=d.tolist(),likelihood_z=ell.tolist(),
        constraint_raw=c_raw.tolist(),constraint_z=c.tolist(),constraint_shuffled_z=shuffled.tolist(),
        arithmetic_z=e.tolist(),arithmetic_audits=audits,proxy_z=q.tolist(),J=j.tolist(),
        full_unary=specs['full_constraint'][0].tolist())


def self_test():
    core.self_test();sd.self_test()
    items={r['domain']:r for r in core.BUILTIN}
    expected={'math':('C','simple_interest'), 'logic':('B','categorical_syllogism'),
              'grounded_factual':('D','closed_day'), 'planning':('A','prerequisite'),
              'code':('C','restricted_python'), 'science':('B','ideal_gas')}
    for domain,(expected_label,kind) in expected.items():
        c=derive_constraints(items[domain])
        assert c.supported and c.kind==kind,(domain,c)
        assert [a for a,s in c.option_scores.items() if s==0.]==[expected_label],(domain,c)
        mutated=dict(items[domain]);mutated['answer']='A' if expected_label!='A' else 'D'
        assert derive_constraints(mutated)==c,'Gold must never affect constraint derivation'
    # Test a changed math question and swapped options: verifier must recompute
    # from the QUESTION, not memorized answer labels.
    changed=dict(items['math']);changed['question']=changed['question'].replace('3 years','4 years')
    changed['options']={'A':'$975','B':'$1,125','C':'$1,200','D':'$525'}
    changed['answer']='A' # deliberately wrong gold; must be ignored
    assert derive_constraints(changed).option_scores['C']==0.
    another=dict(items['math']);another['question']=another['question'].replace('$300','$400')
    another['options']={'A':'$700','B':'$1,300','C':'$975','D':'$400'}
    assert derive_constraints(another).option_scores['B']==0.
    unknown={'question':'Explain whether a complex policy is fair.',
             'options':{k:str(i) for i,k in enumerate(LABELS)}}
    assert not derive_constraints(unknown).supported
    assert restricted_python_prints('x = [1, 2]\ny = x\ny.append(3)\nprint(len(x))')=='3'
    for evil in ('import os\nprint(os.getcwd())','print(eval("2+2"))',
                 'x = ().__class__\nprint(x)'):
        try:restricted_python_prints(evil)
        except UnsupportedCode:pass
        else:raise AssertionError('Untrusted Python escaped AST allowlist')
    audit=arithmetic_checks('300 + 300 * (3/4) * 3 = 675\n225 * 3 = 675\n300 + 675 = 975')
    assert len(audit)>=2 and audit[0]['invalid'] and not audit[-1]['invalid'],audit
    # Energy decoupled from gold, and supported constraints change selection.
    fake_paths=[dict(branch=1,prediction='A',path_mean_logp=-.3,trajectory='300+225=525'),
                dict(branch=2,prediction='C',path_mean_logp=-.4,trajectory='225*3=675\n300+675=975')]
    feats=[dict(answer_raw=-.4,delta_distribution=[.1,0,-.1,0]),
           dict(answer_raw=-.4,delta_distribution=[-.1,0,.1,0])]
    args=argparse.Namespace(seed=1,answer_weight=1.,likelihood_weight=.4,
        direction_weight=.65,constraint_weight=3.,arithmetic_weight=.2,
        proxy_weight=1.,kappa=.6,temperature=.8)
    pol,diag=optimize_policies(fake_paths,feats,np.array([-.1,0,.1,0]),
                               derive_constraints(items['math']),args,item_id='mock')
    assert pol['constraint_only']['prediction']=='C'
    assert pol['direct_constraint_verifier']['prediction']=='C'
    assert pol['full_constraint']['prediction']=='C'
    assert all(abs(sum(x['q'])-1.)<1e-8 for x in pol.values() if 'q' in x)
    print('SELF-TEST PASSED: six explicit constraint rules, changed-question recalculation, '
          'gold isolation, strict Python AST, arithmetic audit, zero-score abstention, '
          'same-candidate energy ablations, and shuffled/negative controls.')


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--model',default='Qwen/Qwen2.5-1.5B')
    ap.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--input',default='');ap.add_argument('--domains',default='')
    ap.add_argument('--questions',type=int,default=2);ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--branches',type=int,default=3);ap.add_argument('--completions',type=int,default=2)
    ap.add_argument('--guide-samples',type=int,default=6)
    ap.add_argument('--candidate-samples',type=int,default=6)
    ap.add_argument('--step-tokens',type=int,default=64);ap.add_argument('--completion-tokens',type=int,default=144)
    ap.add_argument('--prior-strength',type=float,default=2.)
    ap.add_argument('--answer-weight',type=float,default=1.)
    ap.add_argument('--likelihood-weight',type=float,default=.4)
    ap.add_argument('--direction-weight',type=float,default=.65)
    ap.add_argument('--constraint-weight',type=float,default=3.,
                    help='Magnitude of exact question-constraint option scores')
    ap.add_argument('--arithmetic-weight',type=float,default=.2)
    ap.add_argument('--proxy-weight',type=float,default=1.)
    ap.add_argument('--proxy-counterfactuals',type=int,default=0,
                    help='Expensive old contrastive question-sensitivity baseline; 0 disables')
    ap.add_argument('--kappa',type=float,default=.6)
    ap.add_argument('--temperature',type=float,default=.8)
    ap.add_argument('--seed',type=int,default=20261122)
    ap.add_argument('--show-paths',action='store_true')
    ap.add_argument('--output',default='qwen_constraint_energy_results.json')
    args=ap.parse_args()
    if args.self_test:self_test();return
    if (args.guide_samples<1 or args.questions<0 or args.candidate_samples<0 or args.branches<2 or
        args.completions<1 or args.proxy_counterfactuals<0 or args.temperature<=0 or args.constraint_weight<0):
        ap.error('Invalid count, temperature or constraint weight')
    rows=core.read_items(args)
    if not rows:raise SystemExit('No problems selected')
    if any('options' not in r for r in rows):
        raise SystemExit('Current experiment requires four-option questions')
    lm=core.QwenFrozen(args.model,args.device,args.threads)
    results=[];start=time.monotonic()
    for ii,item in enumerate(rows,1):
        before=vars(lm.usage).copy()
        print(f'\n[{ii}/{len(rows)}] {item["domain"]}: {item["question"][:130]}',flush=True)
        # VERIFIER HAS NO ACCESS TO GOLD. It must run before generation.
        conditions=derive_constraints(item)
        print(f'  Question constraints: {conditions.kind} '
              f'{"VERIFIED" if conditions.supported else "ABSTAIN"}; {conditions.reason}',flush=True)
        original=core.baselines(lm,item,args)
        prior=lm.choice_probs(core.base_prompt(item)+'\nFinal answer: ')
        p0=sd.normalize([prior[k] for k in LABELS])
        guides=sd.independent_samples(lm,item,args,'guide',args.guide_samples)
        sampled,direction,counts=sd.estimated_direction(p0,guides,args.prior_strength)
        _,paths,_=sd.candidate_pool(lm,item,args)
        selected={'baseline':dict(prediction=original['prediction']),
            'guide_vote':dict(prediction=sd.choose_vote(
                [r['prediction'] for r in guides if r['source']=='explicit'],original['prediction'])),
            'candidate_vote':dict(prediction=sd.choose_vote(
                [r['prediction'] for r in paths],original['prediction']))}
        proxy=None;cf=[]
        if paths:
            feats=sd.posterior_features(lm,item,paths,p0,direction)
            if args.proxy_counterfactuals:
                import qwen_question_grounded_energy as oldq
                cf=oldq.question_counterfactuals(item['question'],args.proxy_counterfactuals)
                proxy=oldq.question_potential(lm,item,paths,cf)['grounding_z']
            pol,diagnostics=optimize_policies(paths,feats,direction,conditions,args,proxy,item['id'])
            selected.update(pol)
        else:
            feats=[];diagnostics={}
        # POST-HOC evaluation only: reference answer never used for selection.
        gold=item.get('answer')
        judgments={k:(None if v.get('prediction') is None else core.evaluate(gold,v['prediction']))
                   for k,v in selected.items()}
        oracle=any(core.evaluate(gold,p['prediction']) for p in paths) if gold else None
        print(f'  baseline={original["prediction"]} paths={len(paths)} candidate_oracle={oracle} '
              f'guides_explicit={int(counts.sum())}/{len(guides)} '
              f'counts={dict(zip(LABELS,counts.astype(int).tolist()))}',flush=True)
        for name,result in selected.items():
            verdict=('CORRECT' if judgments[name] else ('wrong' if judgments[name] is False else 'UNSCORED'))
            qstr=f' qmax={max(result["q"]):.3f}' if 'q' in result else ''
            print(f'  {name:28s} {str(result.get("prediction")):>4s} {verdict}{qstr}',flush=True)
        if args.show_paths:
            for i,p in enumerate(paths):
                score=conditions.option_scores[p['prediction']]
                audits=diagnostics.get('arithmetic_audits',[])
                failures=sum(a['invalid'] for a in audits[i]) if audits else 0
                print(f'    PATH {i+1:2d} origin={p.get("origin")} ans={p["prediction"]} '
                    f'constraint={score:+g} arithmetic_errors={failures} '
                    f'gold_POST_HOC={core.evaluate(gold,p["prediction"])}',flush=True)
                print('      '+p['trajectory'][:240].replace('\n',' / '),flush=True)
        after=vars(lm.usage).copy()
        usage={k:after[k]-before[k] for k in before}
        results.append(dict(id=item['id'],domain=item['domain'],question=item['question'],
            options=item['options'],gold=gold,baseline=original,constraints=asdict(conditions),
            guides=guides,guide_counts=counts.tolist(),p0=p0.tolist(),
            sample_direction=direction.tolist(),sampled_distribution=sampled.tolist(),
            paths=paths,features=feats,proxy_counterfactuals=cf,
            diagnostics=diagnostics,selected=selected,correctness=judgments,
            candidate_oracle=oracle,usage=usage))
        Path(args.output).write_text(json.dumps(dict(config=vars(args),results=results,
            elapsed_s=time.monotonic()-start,total_usage=vars(lm.usage)),indent=2))
        print(f'  saved {args.output}',flush=True)
    scored=[r for r in results if r['gold'] is not None]
    print('\n====== QUESTION-CONSTRAINT ENERGY SUMMARY ======',flush=True)
    if scored:
        keys=list(scored[0]['selected'])
        for key in keys:
            valid=[r for r in scored if r['selected'][key].get('prediction') is not None]
            print(f'  {key:28s} {sum(r["correctness"][key] for r in valid)}/{len(valid)} '
                  f'(answered) / {len(scored)} (total)',flush=True)
        cov=sum(r['constraints']['supported'] for r in scored)
        print(f'  Deterministic verifier coverage: {cov}/{len(scored)}',flush=True)
    print('WARNING: direct constraint solver may make neural energy redundant. '
          'Do NOT claim universal question-grounding or novelty from these hand-scoped rules.',flush=True)


if __name__=='__main__':main()
