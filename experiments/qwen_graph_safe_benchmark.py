#!/usr/bin/env python3
"""Spectral collective DFT: controlled feasibility test (NO model training).

This is an exploratory mathematical test, NOT evidence of improved LLM reasoning.

Synthetic test compares on exactly the same linear constraint system A z = b:
  LS                   : ordinary least squares + shared graph prior
  Huber                : robust least squares + shared prior
  independent_DFT      : entropy/mixture-likelihood reliability, uncoupled (kappa=0)
  collective_DFT       : entropy/mixture-likelihood reliability with graph interaction
  spectral_DFT         : EXACT SAME collective free energy as collective_DFT;
                         Fourier-preconditioned conjugate gradients for z-update
  spectral_kernel_DFT  : NEW frequency-dependent graph interaction; Fourier
                         modes have a different reliability smoothness penalty

The graph Fourier transform accelerates a linear system, but DOES NOT create a
more informative objective. Spectral and direct methods should agree upon
convergence; differences mean convergence/implementation issues.

The correlated-bias scenario shows how mutually consistent incorrect
constraints can defeat any consistency-only method.

Additional `--mode cache --input qwen_collective_syndrome_results.json` checks
previous real Qwen equations. Those contain only the single unknown X. Their
variable graph has dimension ONE and CANNOT meaningfully test graph Fourier.

Requires: numpy, scipy. No Qwen weights or Internet required.

Examples:
  python qwen_spectral_collective_dft.py --self-test
  python qwen_spectral_collective_dft.py --mode synthetic --trials 5 --size 24
  python qwen_spectral_collective_dft.py --mode synthetic --scenario correlated --trials 5
  python qwen_spectral_collective_dft.py --mode cache --input qwen_collective_syndrome_results.json
"""
from __future__ import annotations
import argparse
import ast
import re
import json
import math
import hashlib
import time
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.special import expit
from scipy.sparse.linalg import cg, LinearOperator

METHODS = ('LS', 'Huber', 'independent_DFT', 'collective_DFT',
           'spectral_DFT', 'spectral_kernel_DFT')
EPS = 1e-10


def ring_laplacian(n):
    B = np.zeros((n, n))
    for i in range(n):
        B[i, i] = 1
        B[i, (i + 1) % n] = -1
    return B.T @ B


def credibility_laplacian(A, k=4):
    """Connect equations with shared variable support (NO answer key involved)."""
    support = (np.abs(A) > 1e-12).astype(float)
    similarities = support @ support.T
    diag = np.maximum(np.sum(support, axis=1), 1)
    similarities /= np.sqrt(diag[:, None] * diag[None, :])
    np.fill_diagonal(similarities, 0)
    m = len(A)
    W = np.zeros((m, m))
    for i in range(m):
        choices = np.argsort(-similarities[i])[:k]
        for j in choices:
            if similarities[i, j] > 0:
                W[i, j] = similarities[i, j]
    W = np.maximum(W, W.T)
    # Bound row sums to prevent smoothing from overwhelming the entropy term.
    maxdegree = max(float(W.sum(axis=1).max()), 1)
    W /= maxdegree
    return np.diag(W.sum(axis=1)) - W


def spectral_interaction(L, cutoff=0.35):
    """Graph spectral kernel K=U diag(g(lambda)) U^T, g(l)=l^2/(l+cutoff).

    Scaled to the same trace as L for a fairer magnitude comparison.
    This CHANGES the free energy, unlike a Fourier preconditioner.
    """
    vals, U = eigh(L)
    vals = np.maximum(vals, 0.)
    g = vals*vals/np.maximum(vals+cutoff, 1e-10)
    if g.sum() > 1e-12:
        g *= float(vals.sum()/g.sum())
    K = (U*g)@U.T
    return .5*(K+K.T)


def make_problem(n, sigma, bad_fraction, bad_scale, rng, scenario='random'):
    """Generate a smooth latent field with redundant, partially corrupted constraints."""
    if n < 8:
        raise ValueError('Need --size >= 8')
    t = np.arange(n)
    z_true = (0.5 + 1.6 * np.sin(2*np.pi*t/n + 0.3)
              + .7 * np.cos(4*np.pi*t/n - 0.8))
    # Mildly different truth for each trial, but never use it in inference.
    z_true += rng.normal(0, .035, size=n)
    rows, labels = [], []
    for i in range(n):
        row = np.zeros(n); row[i] = 1; row[(i+1)%n] = -1
        rows.append(row); labels.append('edge')
    for i in range(0, n, 2):
        row = np.zeros(n); row[i] = 1; row[(i+3)%n] = -1
        rows.append(row); labels.append('chord')
    for i in range(0, n, 3):
        row = np.zeros(n); row[i] = 1
        rows.append(row); labels.append('anchor')
    for i in range(0, n, 2):
        row = np.zeros(n); row[i] = 1; row[(i+1)%n] = 1
        rows.append(row); labels.append('sum')
    A = np.asarray(rows)
    labels = np.asarray(labels)
    b = A @ z_true + rng.normal(0, sigma, len(A))
    bad = np.zeros(len(A), dtype=bool)
    if scenario == 'random':
        count = max(1, int(round(bad_fraction * len(A))))
        indices = rng.choice(len(A), count, replace=False)
        bad[indices] = True
        b[indices] += rng.choice([-1, 1], count) * rng.uniform(bad_scale*.65, bad_scale*1.35, count)
    elif scenario == 'correlated':
        # Global coherent bias: observations are EXACTLY consistent with
        # z_fake=z_true+bad_scale. Difference constraints remain unchanged;
        # absolute anchors shift by delta and pair sums shift by 2*delta.
        # From (A,b) alone the true and shifted states are unidentifiable.
        bias = A @ (np.ones(n)*bad_scale)
        bad = np.abs(bias) > 1e-12
        b += bias
    elif scenario == 'clean':
        pass
    else:
        raise ValueError('Unknown scenario')
    return {'A': A, 'b': b, 'truth': z_true, 'bad': bad, 'labels': labels,
            'Lx': ring_laplacian(n), 'Lc': credibility_laplacian(A)}


def solve_weighted(problem, weights, ridge, smooth, spectral=False, ft=None):
    A, b, Lx = problem['A'], problem['b'], problem['Lx']
    n = A.shape[1]
    H = A.T @ (weights[:, None] * A) + ridge*np.eye(n) + smooth*Lx
    H = .5*(H + H.T)
    rhs = A.T @ (weights*b)
    niters = [0]

    def cb(_):
        niters[0] += 1

    M = None
    if spectral:
        if ft is None:
            _, U = eigh(Lx)
        else:
            U = ft
        # Diagonal of actual Hessian IN graph Fourier coordinates. This is a
        # Jacobi preconditioner in the eigenbasis, not a new objective/prior.
        fourier_diag = np.maximum(np.sum(U * (H @ U), axis=0), 1e-9)
        def precond(v):
            return U @ ((U.T @ v)/fourier_diag)
        M = LinearOperator((n, n), matvec=precond, dtype=float)
    sol, info = cg(H, rhs, x0=np.zeros(n), M=M, rtol=1e-10, atol=1e-11,
                   maxiter=max(500, 10*n), callback=cb)
    if info != 0:
        raise RuntimeError(f'CG did not converge: {info}')
    return sol, niters[0]


def huber_fit(problem, sigma, ridge, smooth, steps=20):
    weights = np.full(len(problem['b']), 1.0/(sigma*sigma))
    x, ct = solve_weighted(problem, weights, ridge, smooth)
    total = ct
    for _ in range(steps):
        r = (problem['A'] @ x - problem['b']) / sigma
        # Huber cutoff; use same shared graph regularization as all other fits.
        w = np.minimum(1., 1.5/np.maximum(np.abs(r), 1e-12))/sigma**2
        new, ct = solve_weighted(problem, w, ridge, smooth)
        total += ct
        if np.linalg.norm(x-new) < 1e-7*max(1, np.linalg.norm(x)):
            x = new; break
        x = new
    return x, total


def free_energy(x, p, prob, sigma, sigma_bad, pi, ridge, smooth, kappa):
    r = prob['A'] @ x - prob['b']
    p = np.clip(p, EPS, 1-EPS)
    # Variational free energy for a mixture of narrow/wide Gaussian errors.
    local = (p*(.5*(r/sigma)**2+math.log(sigma)-math.log(pi))
             +(1-p)*(.5*(r/sigma_bad)**2+math.log(sigma_bad)-math.log(1-pi))
             +p*np.log(p)+(1-p)*np.log(1-p))
    return (float(local.sum()) + .5*ridge*float(x@x)
            + .5*smooth*float(x@prob['Lx']@x)
            + .5*kappa*float(p@prob['Lc']@p))


def update_p(x, p, prob, sigma, sigma_bad, pi, kappa):
    """Minimize F over 0<p<1 with fixed x; convex subproblem."""
    from scipy.optimize import minimize
    r = prob['A'] @ x - prob['b']
    delta = (.5*(r*r)*(1/sigma**2-1/sigma_bad**2)
             +math.log(sigma/sigma_bad) -math.log(pi/(1-pi)))
    Lc = prob['Lc']
    def obj_grad(v):
        v = np.clip(v, EPS, 1-EPS)
        f = (float(delta@v)
             +float((v*np.log(v)+(1-v)*np.log(1-v)).sum())
             +.5*kappa*float(v@Lc@v))
        grad = delta + np.log(v/(1-v)) + kappa*(Lc@v)
        return f, grad
    res = minimize(obj_grad, p, jac=True, method='L-BFGS-B',
                   bounds=[(1e-7, 1-1e-7)]*len(p),
                   options={'maxiter': 130, 'ftol': 1e-12, 'gtol': 2e-7})
    # Bounded optimizer can stop on boundary and still give a valid p.
    return np.clip(res.x, 1e-7, 1-1e-7), int(res.nit)


def dft_fit(problem, sigma, sigma_bad, pi, ridge, smooth, kappa, mode='direct',
            init=None, iters=20, ft=None):
    x = (init.copy() if init is not None else np.zeros(problem['A'].shape[1]))
    r = problem['A']@x - problem['b']
    z = (math.log(pi/(1-pi)) + math.log(sigma_bad/sigma)
         +.5*r*r*(1/sigma_bad**2-1/sigma**2))
    p = np.clip(expit(z), 1e-7, 1-1e-7)
    trace, cg_steps, p_steps = [], 0, 0
    for _ in range(iters):
        # Exact minimization in credibility weights p, then latent quantities x.
        p, subit = update_p(x, p, problem, sigma, sigma_bad, pi, kappa)
        p_steps += subit
        weights = p/sigma**2 + (1-p)/sigma_bad**2
        xnew, steps = solve_weighted(problem, weights, ridge, smooth,
                                    spectral=(mode=='spectral'), ft=ft)
        cg_steps += steps
        fnew = free_energy(xnew, p, problem, sigma, sigma_bad, pi, ridge, smooth, kappa)
        trace.append(fnew)
        if np.linalg.norm(xnew-x) < 1e-7*max(1, np.linalg.norm(x)):
            x = xnew; break
        x = xnew
    return {'x': x, 'p': p, 'F': trace[-1], 'trace': trace,
            'outer': len(trace), 'cg_iter': cg_steps, 'p_iter': p_steps}


def metrics(x, truth, p=None, bad=None):
    result = {'rmse': float(np.sqrt(np.mean((x-truth)**2)))}
    if p is not None:
        pred = p < .5
        tp = int(np.count_nonzero(pred & bad))
        fp = int(np.count_nonzero(pred & ~bad))
        fn = int(np.count_nonzero(~pred & bad))
        result['precision'] = tp/(tp+fp) if tp+fp else None
        result['recall'] = tp/(tp+fn) if tp+fn else 0.
        result['flags'] = int(pred.sum())
    return result


def run_one(args, rng):
    prob = make_problem(args.size, args.sigma, args.outlier_fraction,
                        args.outlier_scale, rng, args.scenario)
    prior = {'sigma': args.sigma, 'sigma_bad': args.sigma_bad,
             'pi': args.pi, 'ridge': args.ridge, 'smooth': args.smooth}
    _, U = eigh(prob['Lx'])
    t0 = time.monotonic()
    ls, ls_iter = solve_weighted(prob, np.full(len(prob['b']), 1/args.sigma**2),
                                 args.ridge, args.smooth)
    huber, hub_iter = huber_fit(prob, args.sigma, args.ridge, args.smooth)
    indep = dft_fit(prob, **prior, kappa=0, init=huber, iters=args.iters)
    coll = dft_fit(prob, **prior, kappa=args.kappa, init=huber, iters=args.iters)
    spec = dft_fit(prob, **prior, kappa=args.kappa, init=huber,
                   iters=args.iters, mode='spectral', ft=U)
    spectral_prob = {**prob, 'Lc': spectral_interaction(prob['Lc'], args.cutoff)}
    spectral_kernel = dft_fit(spectral_prob, **prior, kappa=args.kappa, init=huber,
                              iters=args.iters, mode='spectral', ft=U)
    results = {
        'LS': {'x': ls, 'cg_iter': ls_iter},
        'Huber': {'x': huber, 'cg_iter': hub_iter},
        'independent_DFT': indep, 'collective_DFT': coll, 'spectral_DFT': spec,
        'spectral_kernel_DFT': spectral_kernel,
    }
    out = {k: {'metrics': metrics(v['x'], prob['truth'], v.get('p'), prob['bad']),
               'cg_iter': int(v['cg_iter']), 'F': v.get('F'),
               'outer': v.get('outer')}
           for k, v in results.items()}
    # Strict equivalence test: same energy and minimizer, only solver differs.
    out['spectral_vs_direct_max_abs'] = float(np.max(np.abs(coll['x']-spec['x'])))
    out['spectral_vs_direct_energy_gap'] = float(abs(coll['F']-spec['F']))
    out['bad_constraints'] = int(prob['bad'].sum())
    out['m_constraints'] = int(len(prob['b']))
    out['elapsed_sec'] = round(time.monotonic()-t0, 3)
    return out


def synthetic(args):
    rng = np.random.default_rng(args.seed)
    records = []
    print(f'SYNTHETIC | n={args.size} | trials={args.trials} | scenario={args.scenario} | '
          f'outliers={args.outlier_fraction} | kappa={args.kappa}', flush=True)
    print('Synthetic truth is used ONLY for metrics. All methods see the same A, b and priors.', flush=True)
    for t in range(args.trials):
        out = run_one(args, rng)
        records.append(out)
        print(f'  Trial {t+1:02d}: bad={out["bad_constraints"]}/{out["m_constraints"]} | '
              + '  '.join(f'{name}={out[name]["metrics"]["rmse"]:.4f}' for name in METHODS)
              + f' | spectral/direct |dx|max={out["spectral_vs_direct_max_abs"]:.2e}', flush=True)
    print('\nSUMMARY (mean RMSE across independent synthetic trials; LOWER IS BETTER)')
    for name in METHODS:
        errs = np.array([v[name]['metrics']['rmse'] for v in records])
        its = np.array([v[name]['cg_iter'] for v in records])
        print(f'  {name:20s} RMSE={errs.mean():.5f} ± {errs.std(ddof=1) if len(errs)>1 else 0:.5f}'
              f' | median={np.median(errs):.5f} | mean_CG_iters={its.mean():.1f}')
    print('  spectral/direct max discrepancy = '
          f'{max(v["spectral_vs_direct_max_abs"] for v in records):.3e}; '
          'both optimize IDENTICAL free energy.')
    print('  NOTE: spectral_DFT changes PRECONDITIONING only (same energy as collective_DFT).')
    print('  NOTE: spectral_kernel_DFT changes the FREE ENERGY via frequency-dependent interactions.')
    print('  NOTE: DFT here means a DFT-INSPIRED variational binary-reliability free energy; '
          'NOT a demonstrated language-model density functional.')
    if args.scenario == 'correlated':
        print('  NEGATIVE CONTROL: coherent incorrect constraints can yield globally plausible '
              'but incorrect states. No algorithm can infer their correctness from redundancy alone.')
    result = {'config': {k: v for k, v in vars(args).items() if k!='self_test'},
              'trials': records}
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2), encoding='utf-8')
        print('Saved:', Path(args.output).resolve())


def cache_diagnostic(args):
    data = json.loads(Path(args.input).read_text(encoding='utf-8'))
    items = data.get('items', [])
    if not items:
        raise SystemExit('No items found in prior qwen_collective_syndrome_results.json')
    print('REAL QWEN CACHE DIAGNOSTIC: Only one variable X is present in the extracted equations.')
    print('Graph Fourier dimension = 1, so this cannot test spectral collective correction.')
    for i, row in enumerate(items[:args.questions], 1):
        checks = row.get('final_valid', [])
        roots = [float(c['root']) for c in checks if c.get('root') is not None]
        cand = [c.get('answer') for c in row.get('candidates', [])]
        gold = row.get('gold_evaluation_only')
        print(f'[{i}] {row.get("question", "")[:115]}')
        print(f'    candidates={cand}; equation roots={roots}; gold (evaluation only)={gold}')
        if roots:
            print(f'    root median={float(np.median(roots)):.6g}; '
                  f'consistent roots do NOT establish correct semantics.')
        else:
            print('    no accepted equation roots')
    print('For a meaningful Fourier experiment, obtain MULTI-VARIABLE constraints, not just X.')



# ---------------------------- OPTIONAL REAL-QWEN TEST ----------------------
# This is a SCAFFOLDED variable-extraction probe, not a general language solver.
# The meanings of variables are provided, but NO mathematical relationships,
# numeric solutions or reference answers are passed to Qwen.
SCHEMAS = [
    ('students', ('tennis', 'volleyball'),
     [('T','students playing tennis'), ('V','students playing volleyball'),
      ('B','boys playing soccer'), ('G','girls playing soccer'), ('X','total students')]),
    ('brenda', ('brenda', 'interest'),
     [('P','principal invested'), ('R','annual rate as a decimal'),
      ('Y','number of years'), ('I','total accumulated interest'),
      ('X','final amount of money')]),
    ('charmaine', ('charmaine', 'years'),
     [('A','current age'), ('F','age twelve years from now'),
      ('X','age four years from now')]),
    ('joe', ('joe', 'cars'),
     [('R','cars Robert owns'), ('J','cars Joe initially owns'),
      ('S','cars Joe sells'), ('M','cars Joe gives away'),
      ('X','cars remaining with Joe')]),
]


def schema_for(question):
    q = question.lower()
    for tag, words, schema in SCHEMAS:
        if all(w in q for w in words):
            return tag, schema
    return None, None


def affine_expr(node, variables, anchors=None):
    """Parse affine arithmetic safely; no eval, calls, nonlinear products, or unknown names."""
    size = len(variables)
    if isinstance(node, ast.Expression):
        return affine_expr(node.body, variables, anchors)
    if isinstance(node, ast.Name) and node.id in variables:
        if anchors and node.id in anchors:
            return np.zeros(size), float(anchors[node.id])
        c = np.zeros(size); c[variables.index(node.id)] = 1.
        return c, 0.
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return np.zeros(size), float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        c, k = affine_expr(node.operand, variables, anchors)
        return (-c, -k) if isinstance(node.op, ast.USub) else (c, k)
    if isinstance(node, ast.BinOp):
        a, x = affine_expr(node.left, variables, anchors)
        b, y = affine_expr(node.right, variables, anchors)
        if isinstance(node.op, ast.Add): return a+b, x+y
        if isinstance(node.op, ast.Sub): return a-b, x-y
        if isinstance(node.op, ast.Mult):
            if np.any(a) and np.any(b): raise ValueError('nonlinear multiplication')
            return a*y+b*x, x*y
        if isinstance(node.op, ast.Div):
            if np.any(b) or abs(y)<1e-12: raise ValueError('division by variable or zero')
            return a/y, x/y
    raise ValueError('unsupported expression')


def parse_affine_equations(raw, variables):
    """Extract safe affine equations; substitute generated constant anchors ONLY
    when necessary to linearize a product of variables. This does not check
    whether the model-generated anchors represent the original question.
    """
    raw = re.split(r'(?im)^[ \t]*(?:END|Question:|Problem:)[ \t]*', raw)[0]
    prepared=[]
    for line in re.split(r"[\n;]", raw)[:24]:
        ln = re.sub(r'^\s*(?:\d+[).:]\s*|[-*]\s*|EQUATION\s*:\s*)', '', line.strip(), flags=re.I)
        ln = ln.replace('×','*').replace('÷','/').replace('−','-').replace('$','')
        ln = re.sub(r'(\d+(?:\.\d+)?)\s*%', lambda m:f'({float(m.group(1))/100:g})', ln)
        ln = ln.strip('`.; ')
        # Safe implicit multiplication normalization: 2T -> 2*T, RY -> R*Y,
        # P(1+R*Y) -> P*(1+R*Y), 2(6) -> 2*(6). The AST parser still
        # restricts every accepted expression to arithmetic on named vars.
        ln = re.sub(r'(?<=\d)(?=[A-Z])', '*', ln)
        ln = re.sub(r'(?<=[A-Z])(?=[A-Z])', '*', ln)
        ln = re.sub(r'(?<=[A-Z0-9])\s*(?=\()', '*', ln)
        if ln.count('=') != 1 or len(ln)>100: continue
        try:
            lhs, rhs = ln.split('=')
            left = ast.parse(lhs.strip(), mode='eval')
            right = ast.parse(rhs.strip(), mode='eval')
            prepared.append((ln,left,right))
        except (SyntaxError, ValueError):
            continue
    anchors={}; conflicts=set()
    for ln, left, right in prepared:
        if isinstance(left.body, ast.Name) and left.body.id in variables and left.body.id != 'X':
            name=left.body.id
            try:
                c, value=affine_expr(right, variables)
                if not np.any(c) and math.isfinite(value):
                    if name in anchors and abs(anchors[name]-value)>1e-7:
                        conflicts.add(name)
                    else: anchors[name]=value
            except (ValueError, TypeError):
                pass
    anchors={k:v for k,v in anchors.items() if k not in conflicts}
    entries=[]
    for ln,left,right in prepared:
        try:
            try:
                al,bl=affine_expr(left,variables)
                ar,br=affine_expr(right,variables)
            except ValueError:
                # Only needed when a model wrote e.g. I=P*R*Y, after defining
                # R=.75, Y=3. Prevent substitution of the LHS itself.
                lhs_name=left.body.id if isinstance(left.body, ast.Name) else None
                al,bl=affine_expr(left,variables,{k:v for k,v in anchors.items() if k!=lhs_name})
                ar,br=affine_expr(right,variables,anchors)
            a=al-ar; b=br-bl
            if not np.all(np.isfinite(a)) or not np.isfinite(b) or max(abs(b), np.max(abs(a)))>1e7: continue
            if np.linalg.norm(a)<1e-10: continue
            if np.abs(a[variables.index('X')])>0 and np.count_nonzero(abs(a)>1e-9)==1:
                continue
            entries.append({'text':ln, 'a':a, 'b':float(b)})
        except (ValueError, SyntaxError, TypeError, OverflowError):
            continue
    return entries


def graph_from_equations(rows, variables):
    # One error-prone relationship source: all constraints are generated by Qwen.
    # Deduplicate identical linear relationships to avoid counting same wording
    # several times as independent evidence.
    uniq={}
    for row in rows:
        a=row['a'].copy(); b=float(row['b'])
        scale=max(np.linalg.norm(a), 1e-12); a/=scale; b/=scale
        idx=np.flatnonzero(abs(a)>1e-10)
        if len(idx) and a[idx[0]]<0: a=-a; b=-b
        key=tuple(np.round(np.r_[a,b],5))
        if key not in uniq: uniq[key]={'a':a,'b':b,'text':row['text']}
    uniq=list(uniq.values())
    if not uniq: return None, uniq
    A=np.array([e['a'] for e in uniq]); b=np.array([e['b'] for e in uniq]); n=len(variables)
    # Variable dependency graph based only on which variables appear together.
    W=np.zeros((n,n))
    for a in A:
        js=np.flatnonzero(abs(a)>1e-10)
        for i in js:
            for j in js:
                if i!=j: W[i,j]+=1
    W=W/max(W.sum(axis=1).max(),1)
    Lx=np.diag(W.sum(axis=1))-W
    return {'A':A, 'b':b, 'Lx':Lx, 'Lc':credibility_laplacian(A)}, uniq


def relation_prompt(question, schema, style):
    var='; '.join(f'{name}={meaning}' for name,meaning in schema)
    prefix=(
      'Express the question as small equations relating the named quantities. '
      'Do not calculate the requested answer. Use variable names exactly as listed. '
      'Write ONLY one equation per line with =, arithmetic and numbers; finish with END. '
      'Use numeric factors rather than multiplying unknown variables when possible.\n'
      'Example question: A shop has 7 apples, receives 4 more, and then sells 3. How many remain?\n'
      'Variables: A=initial apples; B=apples received; C=apples sold; X=apples remaining\n'
      'EQUATIONS:\nA = 7\nB = 4\nC = 3\nX = A + B - C\nEND\n\n'
    )
    flavor=['Write the simplest direct relationships.',
            'Extract given quantities first, then their dependencies.',
            'Use balance equations to express the requested quantity.',
            'Express constraints without using a final numeric answer.'][style%4]
    return prefix+f'{flavor}\nQuestion: {question}\nVariables: {var}\nEQUATIONS:\n'


def read_qwen_cache(path, nquestions):
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    out=[]
    for item in data.get('items',[]):
        if 'question' not in item or 'gold_evaluation_only' not in item: continue
        tag,schema=schema_for(item['question'])
        if not schema: continue
        candidates=item.get('candidates',[])
        base = candidates[0].get('answer') if candidates else None
        out.append((tag,schema,item['question'],base,item['gold_evaluation_only']))
        if nquestions>0 and len(out)>=nquestions: break
    if not out:
        raise SystemExit('Expected qwen_collective_syndrome_results.json with question/gold/candidates.')
    return out


# Built-in additional cases to avoid requiring a cache that contains only
# the first two pilot questions. Reference answers are evaluation-only.
BUILTIN_CASES = {
    'students': {
        'question': ('There are 6 students playing tennis and twice that number playing volleyball. '
                     'There are 16 boys and 22 girls playing soccer. If each student only participates '
                     'in one group, how many students are there in total?'),
        'gold':56.0,
        'schema':[('T','students playing tennis'),('V','students playing volleyball'),
                  ('B','boys playing soccer'),('G','girls playing soccer'),('X','total students')],
    },
    'brenda': {
        'question': ('Brenda invested $300 into a scheme that accumulates simple interest at the '
                     'rate of three-quarters of the original amount per year. How much in total '
                     'will she have after 3 years?'),
        'gold':975.0,
        'schema':[('P','principal invested'),('R','annual interest rate as a decimal'),
                  ('Y','number of years'),('I','total interest earned'),('X','final amount of money')],
    },
    'charmaine': {
        'question':'Charmaine will be 16 years old in 12 years. How old will she be 4 years from now?',
        'gold':8.0,
        'schema':[('A','current age'),('F','age twelve years from now'),('X','age four years from now')],
    },
    'joe': {
        'question': ('Joe has twice as many cars as Robert. He sells 20% of them and gives away '
                     'twice as many cars as the number he sold to his mother. If Robert has 20 cars, '
                     'how many cars does Joe remain with after selling and giving some to his mother?'),
        'gold':16.0,
        'schema':[('R','cars Robert owns'),('J','cars Joe initially owns'),
                  ('S','cars Joe sells'),('M','cars Joe gives away'),('X','cars remaining with Joe')],
    },
    'marbles': {
        'question':'Lina starts with 18 marbles, gives 5 to Omar, and then buys twice as many marbles as she gave away. How many does she have now?',
        'gold':23.0,
        'schema':[('M','marbles initially owned'),('G','marbles given away'),('B','marbles bought'),('X','marbles remaining')],
    },
    'pencils': {
        'question':'A box contains 24 pencils. Two thirds of them are handed out, and then 5 new pencils are added. How many pencils are in the box now?',
        'gold':13.0,
        'schema':[('P','initial pencils'),('H','pencils handed out'),('A','pencils added'),('X','final pencils in the box')],
    },
    'water': {
        'question':'A tank contains 80 liters of water. Twenty-five percent is drained, and then 12 liters are added. How many liters are in the tank now?',
        'gold':72.0,
        'schema':[('W','initial liters of water'),('D','liters drained'),('A','liters added'),('X','final liters of water')],
    },
    'tickets': {
        'question':'A museum sells 15 adult tickets at 12 dollars each and 8 child tickets at 7 dollars each. What is its total revenue in dollars?',
        'gold':236.0,
        'schema':[('A','number of adult tickets'),('B','price of each adult ticket'),('C','number of child tickets'),('D','price of each child ticket'),('X','total ticket revenue')],
    },
    'train': {
        'question':'A train travels 150 kilometers in 3 hours at a constant speed. How far does it travel in 5 hours?',
        'gold':250.0,
        'schema':[('D','distance traveled in the initial trip'),('T','duration of initial trip'),('V','speed per hour'),('H','duration of target trip'),('X','target distance traveled')],
    },
    'workers': {
        'question':'Four workers each assemble 9 widgets per hour. How many widgets do they assemble together in 3 hours?',
        'gold':108.0,
        'schema':[('W','number of workers'),('R','widgets per worker per hour'),('H','number of hours'),('X','total widgets assembled')],
    },
    'discount': {
        'question':'A jacket costs 120 dollars. Its price is discounted by 25 percent, and then an additional 10-dollar coupon is applied. What is the final price?',
        'gold':80.0,
        'schema':[('P','original jacket price'),('D','fractional discount rate'),('C','additional coupon amount'),('X','final jacket price')],
    },
    'savings': {
        'question':'Maya starts with 200 dollars. She deposits 45 dollars each week for 4 weeks and then spends 30 dollars. How much money remains?',
        'gold':350.0,
        'schema':[('P','initial dollars'),('D','weekly dollars deposited'),('W','number of weeks'),('S','dollars spent'),('X','remaining dollars')],
    },
    'age_pair': {
        'question':'Nora is 5 years older than Leo, and together their ages add up to 31 years. How old is Nora?',
        'gold':18.0,
        'schema':[('N','current age of Nora'),('L','current age of Leo'),('T','sum of their ages'),('X','age of Nora asked in the question')],
    },
    'books': {
        'question':'A bookstore starts with 90 books. It sells one third of the books and receives 14 more books. How many books are in stock?',
        'gold':74.0,
        'schema':[('B','initial books'),('S','books sold'),('R','books restocked'),('X','books remaining in stock')],
    },
    'rice': {
        'question':'A recipe for 4 people uses 300 grams of rice. How many grams of rice are needed for 10 people with the same portions?',
        'gold':750.0,
        'schema':[('N','number of people in original recipe'),('G','rice grams in original recipe'),('T','number of people in new recipe'),('X','rice grams needed')],
    },
}


def solve_single_graph(equations, variables):
    """Solve one graph independently, without gold. Never pool contradictory graphs."""
    prob, uniq = graph_from_equations(equations, variables)
    n=len(variables)
    rank=int(np.linalg.matrix_rank(prob['A'])) if prob is not None else 0
    output={'parsed':len(equations),'unique':len(uniq),'rank':rank,
            'nvars':n,'answer':None,'residual':None,'status':'underdetermined'}
    if prob is None or rank<n:
        return output
    x=np.linalg.lstsq(prob['A'],prob['b'],rcond=None)[0]
    residual=np.linalg.norm(prob['A']@x-prob['b'])
    normalized=float(residual/max(np.linalg.norm(prob['b']),1.))
    output.update(answer=float(x[variables.index('X')]), residual=normalized,
                  status='solved' if normalized<=1e-5 else 'conflicting-equations')
    # If equations conflict internally, record but don't use as a trusted vote.
    return output


def qwen_graph(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
    if args.cases:
        names=[x.strip().lower() for x in args.cases.split(',') if x.strip()]
        unknown=[x for x in names if x not in BUILTIN_CASES]
        if unknown: raise SystemExit('Unknown cases: '+','.join(unknown)+
                    '. Available: '+','.join(BUILTIN_CASES))
        rows=[]
        for name in names[:args.questions if args.questions>0 else None]:
            rec=BUILTIN_CASES[name]
            tag,schema=name,rec['schema']
            rows.append((tag,schema,rec['question'],None,rec['gold']))
    else:
        rows=read_qwen_cache(args.input,args.questions)
    torch.set_num_threads(args.threads)
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    if device=='cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA requested but not available')
    print(f'Loading frozen {args.model} on {device}: {len(rows)} questions',flush=True)
    tok=AutoTokenizer.from_pretrained(args.model)
    model=AutoModelForCausalLM.from_pretrained(args.model,
              dtype=torch.float16 if device=='cuda' else torch.float32).to(device).eval()
    model.requires_grad_(False)
    diagnostics=[]; stats=[]
    final_pattern=re.compile(r'(?im)^\s*Final answer\s*:\s*([^\n]*)')
    number_pattern=re.compile(r'-?\$?\s*\d[\d,]*(?:\.\d+)?')

    class StopAtEquationEnd(StoppingCriteria):
        # The BASE checkpoint often starts generating unrelated new problems
        # after its END sentinel. Stop immediately instead of wasting tokens.
        def __init__(self, prefix_length):
            self.prefix_length=prefix_length
        def __call__(self, input_ids, scores, **kwargs):
            last=tok.decode(input_ids[0,max(self.prefix_length,input_ids.shape[1]-24):],
                            skip_special_tokens=True)
            return bool(re.search(r'(?im)(?:^|\n)\s*END\s*$', last))

    def generation(prompt, seed=None, cap=120, stop_at_end=False):
        inp=tok(prompt,return_tensors='pt',add_special_tokens=False).input_ids.to(device)
        if seed is not None:
            torch.manual_seed(seed)
            if device=='cuda': torch.cuda.manual_seed_all(seed)
        options={'max_new_tokens':cap,'do_sample':seed is not None,
                 'pad_token_id':tok.eos_token_id,'use_cache':True}
        if seed is not None: options.update(temperature=.8,top_p=.95)
        if stop_at_end:
            options['stopping_criteria']=StoppingCriteriaList([StopAtEquationEnd(inp.shape[1])])
        with torch.inference_mode(): output=model.generate(inp,**options)
        return tok.decode(output[0,inp.shape[1]:],skip_special_tokens=True)

    def baseline_sample(q):
        # No gold answer and no graph is supplied to this baseline.
        prefix=('Solve the word problem. Show short calculations. End with exactly '
                '"Final answer: <number>" on its own line.\n\n'
                'Question: Lucia has 9 stickers and gives 4 away. How many remain?\n'
                'Solution:\nLucia has 9 - 4 = 5 stickers.\nFinal answer: 5\n\n'
                'Question: One crate holds 6 pears. How many pears in 5 crates?\n'
                'Solution:\nThere are 6 * 5 = 30 pears.\nFinal answer: 30\n\n'
                f'Question: {q}\nSolution:\n')
        raw=generation(prefix,cap=args.max_baseline_tokens)
        m=final_pattern.findall(raw)
        a=None
        if m:
            num=number_pattern.search(m[0])
            if num:
                try: a=float(num.group().replace('$','').replace(',','').replace(' ',''))
                except ValueError: pass
        return a,raw

    for qnum,(tag,schema,q,base,gold) in enumerate(rows,1):
        variables=[v[0] for v in schema]; all_equations=[]; attempts=[]
        print(f'\n[{qnum}/{len(rows)}] {tag}: {q}',flush=True)
        if args.cases or args.new_baseline:
            base,base_text=baseline_sample(q)
            print('    fresh baseline:',base,'|',repr(base_text[:240]),flush=True)
        else: base_text=None
        for j in range(args.graphs):
            prompt=relation_prompt(q,schema,j)
            raw=generation(prompt,args.seed+qnum*100+j if j>0 else None,args.max_graph_tokens,stop_at_end=True)
            parsed=parse_affine_equations(raw,variables)
            per_graph=solve_single_graph(parsed,variables)
            attempts.append({'style':j,'raw':raw,'parsed':len(parsed),
                             'graph':per_graph,'equations':[e['text'] for e in parsed],
                             '_parsed_entries':parsed})
            all_equations.extend(parsed)
            print(f'    graph {j+1}: {len(parsed)} parsed, rank '
                  f'{per_graph["rank"]}/{len(variables)}, '
                  f'answer={per_graph["answer"]} '
                  f'(relative residual={per_graph["residual"]})',flush=True)
            if args.show_graphs:
                print('       RAW:',repr(raw[:400]),flush=True)
                for e in parsed: print('         ',e['text'],flush=True)
        prob,uniq=graph_from_equations(all_equations,variables)
        rank=int(np.linalg.matrix_rank(prob['A'])) if prob is not None else 0
        pooled={}; status=''
        if prob is None or rank<len(variables):
            status=f'abstain: pooled graph underdetermined (rank {rank}/{len(variables)})'
        elif len(uniq)<len(variables)+1:
            status='abstain: insufficient redundancy for pooled error detection'
        else:
            sigma=args.graph_sigma
            ls,_=solve_weighted(prob,np.ones(len(uniq))/sigma**2,args.ridge,0)
            huber,_=huber_fit(prob,sigma,args.ridge,0)
            params={'sigma':sigma,'sigma_bad':args.graph_sigma_bad,
                    'pi':args.pi,'ridge':args.ridge,'smooth':0,'iters':args.iters,'init':huber}
            indep=dft_fit(prob,**params,kappa=0)
            coll=dft_fit(prob,**params,kappa=args.kappa)
            spec_prob={**prob,'Lc':spectral_interaction(prob['Lc'],args.cutoff)}
            _,U=eigh(prob['Lx'])
            spectral=dft_fit(spec_prob,**params,kappa=args.kappa,mode='spectral',ft=U)
            pooled={'LS':float(ls[variables.index('X')]),
                    'Huber':float(huber[variables.index('X')]),
                    'independent_DFT':float(indep['x'][variables.index('X')]),
                    'collective_DFT':float(coll['x'][variables.index('X')]),
                    'spectral_kernel_DFT':float(spectral['x'][variables.index('X')])}
            status='solved pooled numerical system (equation semantics unverified)'
        valid_individual=[a['graph']['answer'] for a in attempts
                          if a['graph']['status']=='solved' and a['graph']['answer'] is not None]
        individual_consensus=None
        if valid_individual:
            # Diagnostic median only: NOT assumed correct or meaningfully independent.
            individual_consensus=float(np.median(valid_individual))
        print(f'    pooled: unique={len(uniq)}, rank={rank}/{len(variables)}',flush=True)
        print(f'    individual complete graphs={len(valid_individual)}/{len(attempts)} '
              f'| median={individual_consensus}',flush=True)
        # Diagnostic first complete graph; no gold used. This is a risky method.
        first_complete=valid_individual[0] if valid_individual else None
        # Collapse *identical* graph systems: three repeated hypotheses do not
        # provide three independent sources of evidence.
        complete_distinct={}
        for attempt in attempts:
            g=attempt['graph']
            if g['status']!='solved' or g['answer'] is None: continue
            # Use normalized constraint rows from parsed equations saved per attempt.
            parsed_here=attempt.get('_parsed_entries',[])
            normalized=[]
            for eq in parsed_here:
                a=np.array(eq['a']); b=float(eq['b'])
                norm=max(float(np.linalg.norm(a)),1e-12)
                a,b=a/norm,b/norm
                loc=np.flatnonzero(abs(a)>1e-10)
                if len(loc) and a[loc[0]]<0: a,b=-a,-b
                normalized.append(tuple(np.round(np.r_[a,b],6)))
            key=tuple(sorted(set(normalized)))
            if key: complete_distinct.setdefault(key,float(g['answer']))
        independent_answers=list(complete_distinct.values())
        # Conservative rule: at least 2 DISTINCT complete equation systems
        # giving essentially the same answer. Still does NOT prove semantics.
        consensus=None
        if len(independent_answers)>=2 and max(independent_answers)-min(independent_answers)<=0.1:
            consensus=float(np.median(independent_answers))
        safe_fallback=consensus if consensus is not None else base
        print(f'    baseline={base} | first-complete={first_complete} | '
              f'distinct-complete={len(complete_distinct)} | '
              f'consensus={consensus if consensus is not None else "ABSTAIN"}',flush=True)
        print(f'    pooled (DIAGNOSTIC ONLY)={pooled if pooled else "ABSTAIN"}',flush=True)
        def eval_metric(value):
            return (value is not None and math.isclose(float(value),float(gold),
                    rel_tol=1e-4,abs_tol=0.1))
        print(f'    POST-HOC ONLY: gold={gold} | baseline_correct={eval_metric(base)}'
              f' | per-graph_correct={[eval_metric(v) for v in valid_individual]}'
              f' | pooled_LS_correct={eval_metric(pooled.get("LS"))}',flush=True)
        stats.append({'tag':tag,'baseline':eval_metric(base),
                      'first_complete':eval_metric(first_complete),
                      'consensus_fallback':eval_metric(safe_fallback),
                      'first_coverage':first_complete is not None,
                      'consensus_coverage':consensus is not None,
                      'base_value':base,'first_value':first_complete,
                      'consensus_value':consensus})
        diagnostics.append({'tag':tag,'question':q,'variables':variables,
            'baseline':base,'baseline_text':base_text,'gold_evaluation_only':gold,
            'attempts':[{k:v for k,v in attempt.items() if k!='_parsed_entries'} for attempt in attempts],
            'first_complete_graph':first_complete,
            'distinct_complete_graphs':len(complete_distinct),
            'consensus_correction':consensus,
            'consensus_fallback_to_baseline':safe_fallback,
            'pooled_equations':[{'text':e['text'],'a':e['a'].tolist(),'b':e['b']} for e in uniq],
            'pooled_rank':rank,'status':status,'pooled_predictions':pooled,
            'independent_graph_predictions':valid_individual,
            'graph_median_diagnostic':individual_consensus})
    if stats:
        print('\n=== GRAPH INFERENCE ABLATION (gold used for EVALUATION ONLY) ===')
        n=len(stats)
        print(f'  baseline accuracy        {sum(x["baseline"] for x in stats)}/{n}')
        print(f'  first-complete coverage  {sum(x["first_coverage"] for x in stats)}/{n}')
        print(f'  consensus coverage       {sum(x["consensus_coverage"] for x in stats)}/{n}')
        print(f'  conservative fallback   {sum(x["consensus_fallback"] for x in stats)}/{n}')
        pairs=[x for x in stats if x['first_coverage']]
        fixed=sum(not x['baseline'] and x['first_complete'] for x in pairs)
        harmed=sum(x['baseline'] and not x['first_complete'] for x in pairs)
        print(f'  first-complete changed outcomes: fixed={fixed}, damaged={harmed} '
              f'(diagnostic ONLY, no semantic validation)')
        print('  IMPORTANT: distinct prompts can still share correlated semantic errors.')
    path=Path(args.output)
    path.write_text(json.dumps({'config':{k:v for k,v in vars(args).items() if k!='self_test'},
                                'items':diagnostics},indent=2),encoding='utf-8')
    print('\nSaved:',path.resolve())
    print('NOTE: gold answers are used only POST-HOC; variables are scaffolded; '
          'parsing and semantic fidelity remain primary failure modes.',flush=True)

def self_test():
    rng = np.random.default_rng(17)
    obj = make_problem(12, .08, .2, 2., rng)
    assert obj['A'].shape[1] == 12
    assert np.linalg.norm(obj['Lx']@np.ones(12)) < 1e-9
    args = argparse.Namespace(size=12, sigma=.08, outlier_fraction=.2,
        outlier_scale=2., scenario='random', sigma_bad=2.5, pi=.8,
        ridge=1e-4, smooth=1., kappa=1.5, cutoff=.35, iters=18)
    result = run_one(args, np.random.default_rng(16))
    dx = result['spectral_vs_direct_max_abs']
    assert dx < 1e-5, (dx, result)
    ef = result['spectral_vs_direct_energy_gap']
    assert ef < 1e-5, ef
    for name in METHODS:
        assert np.isfinite(result[name]['metrics']['rmse'])
    # Fourier is an orthonormal coordinate transform, and preserves the norm.
    vals, U = eigh(obj['Lx']); z = np.linspace(-1, 1, 12)
    assert np.allclose(np.linalg.norm(U.T@z), np.linalg.norm(z))
    vars_=['P','I','X']
    parsed=parse_affine_equations('P = 300\nI = P * 0.75 * 3\nX = P + I\nEND\n',vars_)
    assert len(parsed)==3
    graph, unique=graph_from_equations(parsed,vars_)
    assert np.linalg.matrix_rank(graph['A'])==3
    solved,_=solve_weighted(graph,np.ones(3)*1e5,1e-6,0)
    assert abs(solved[2]-975)<1e-3
    assert not parse_affine_equations('X = P * I',vars_)
    assert not parse_affine_equations('X = 975',vars_)
    assert len(parse_affine_equations('T=6\nV=2T\nX=T+V\nEND', ['T','V','X']))==3
    assert len(parse_affine_equations('P=300\nR=0.75\nY=3\nI=P(1+RY)\nX=P+I\nEND', ['P','R','Y','I','X']))==5
    vars_b=['P','R','Y','I','X']
    p_b=parse_affine_equations('P=300\nR=0.75\nY=3\nI=P*R*Y\nX=P+I\nEND', vars_b)
    assert len(p_b)==5, [(e['text'],e['a'],e['b']) for e in p_b]
    g_b,_=graph_from_equations(p_b,vars_b)
    assert np.linalg.matrix_rank(g_b['A'])==5
    x_b,_=solve_weighted(g_b, np.ones(5)*1e7, 1e-9,0)
    assert abs(x_b[4]-975)<1e-3
    assert len(parse_affine_equations('R=20; J=2*R\nS=0.2*J\nX=J-S\nEND', ['R','J','S','X']))==4
    print('PASS: synthetic constraints, graph Laplacians, affine parser, variational optimization, '
          'Fourier CG and direct CG equivalence, and metrics.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--mode', choices=('synthetic', 'cache', 'qwen-graph'), default='synthetic')
    p.add_argument('--scenario', choices=('random', 'correlated', 'clean'), default='random')
    p.add_argument('--size', type=int, default=24)
    p.add_argument('--trials', type=int, default=5)
    p.add_argument('--outlier-fraction', type=float, default=.2)
    p.add_argument('--outlier-scale', type=float, default=2.)
    p.add_argument('--sigma', type=float, default=.1)
    p.add_argument('--sigma-bad', type=float, default=2.5)
    p.add_argument('--pi', type=float, default=.8, help='Prior probability a constraint is trustworthy')
    p.add_argument('--ridge', type=float, default=1e-4)
    p.add_argument('--smooth', type=float, default=1., help='Shared graph-smoothness prior on latent quantities')
    p.add_argument('--kappa', type=float, default=1.5, help='Collective reliability interaction strength')
    p.add_argument('--cutoff', type=float, default=.35, help='Spectral interaction kernel cutoff')
    p.add_argument('--iters', type=int, default=22)
    p.add_argument('--seed', type=int, default=20261122)
    p.add_argument('--questions', type=int, default=4)
    p.add_argument('--graphs', type=int, default=3)
    p.add_argument('--graph-sigma', type=float, default=.3)
    p.add_argument('--graph-sigma-bad', type=float, default=3.)
    p.add_argument('--max-graph-tokens', type=int, default=125)
    p.add_argument('--model', default='Qwen/Qwen2.5-0.5B')
    p.add_argument('--cases', default='', help='Comma-separated built-in cases: '+','.join(BUILTIN_CASES))
    p.add_argument('--new-baseline', action='store_true', help='Generate a fresh independent baseline when using cache input')
    p.add_argument('--max-baseline-tokens', type=int, default=192)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--device', choices=('auto','cuda','cpu'), default='auto')
    p.add_argument('--show-graphs', action='store_true')
    p.add_argument('--input', default='qwen_collective_syndrome_results.json')
    p.add_argument('--output', default='qwen_graph_safe_benchmark_results.json')
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test(); return
    if not 0 < args.pi < 1 or args.sigma <= 0 or args.sigma_bad <= args.sigma:
        p.error('Require 0<pi<1 and 0<sigma<sigma-bad')
    if not 0<=args.outlier_fraction<1 or args.trials<1 or args.kappa<0 or args.cutoff<=0:
        p.error('Invalid outlier fraction, trial count, kappa or spectral cutoff')
    if args.mode=='cache':
        cache_diagnostic(args)
    elif args.mode=='qwen-graph':
        qwen_graph(args)
    else:
        synthetic(args)

if __name__ == '__main__':
    main()
