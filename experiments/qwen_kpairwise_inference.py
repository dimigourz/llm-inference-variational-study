#!/usr/bin/env python3
"""K-pairwise-inspired *token-level* inference for frozen Qwen2.5-0.5B.

Research prototype, NOT an Anthropic/Amodei LLM implementation.

Frozen Qwen -> binary hidden-state features -> exact finite-state maximum-entropy
models for correct and incorrect reference continuations:

   log p(s) = sum_i h_i s_i + sum_{i<j} J_ij s_i s_j + V(K) - log Z
   K = sum_i s_i.

At generation time, evaluate each of Qwen's top-k next-token candidates using
its *resulting* hidden activation s(next token), and use a likelihood ratio of
correct/incorrect reference-state distributions to adjust the token logit.

Three ablations: BASE, PAIRWISE, KPAIRWISE.  Qwen weights never change.
The small energy models *are fitted on labelled calibration examples*.

Caveats: expensive per-token lookahead; tiny mathematical demo, not proof of
frontier-LLM methods; answer quality can worsen; no compute-matched baseline.
"""

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize
from scipy.special import logsumexp


def make_questions(n, rng, seen=None):
    """Deterministic ground-truth arithmetic, with distinct train/test problems."""
    seen = set() if seen is None else seen
    out = []
    count = 0
    while len(out) < n:
        count += 1
        if count > 100000:
            raise RuntimeError("Could not construct enough unique problems")
        kind = rng.choice(["+", "-", "*"])
        if kind == "*":
            a, b = rng.randint(2, 15), rng.randint(2, 12)
            val = a * b
        elif kind == "+":
            a, b = rng.randint(10, 79), rng.randint(10, 79)
            val = a + b
        else:
            a, b = rng.randint(30, 99), rng.randint(10, 39)
            val = a - b
        key = (a, kind, b)
        if key in seen:
            continue
        seen.add(key)
        out.append({"a": a, "b": b, "kind": kind, "answer": val,
                    "question": f"{a} {kind} {b} = ?"})
    return out


FEWSHOT = (
    "Question: 7 + 8 = ?\nAnswer: 15\n"
    "Question: 21 - 9 = ?\nAnswer: 12\n"
    "Question: 4 * 6 = ?\nAnswer: 24\n"
)


def prompt_for(q):
    # Base model: deliberately uses few-shot *completion* formatting,
    # not an instruct chat template.
    return FEWSHOT + "Question: " + q["question"] + "\nAnswer:"


def neg_answer(true, rng):
    offset = rng.choice([-13, -9, -5, -3, -2, 2, 3, 5, 9, 13])
    return true + offset


class BinaryFeatures:
    """Fixed selection and thresholds for binary hidden-state activities."""

    def __init__(self, n):
        self.n = n
        self.dims = None
        self.thresholds = None

    def fit(self, positives, negatives):
        x = np.asarray(positives, dtype=np.float64)
        y = np.asarray(negatives, dtype=np.float64)
        pool = np.concatenate([x, y], axis=0)
        pooled_std = np.std(pool, axis=0) + 1e-3
        effect = np.abs(x.mean(axis=0) - y.mean(axis=0)) / pooled_std
        # Select discriminative coordinates. No test data involved.
        self.dims = np.argsort(effect)[-self.n:]
        self.thresholds = np.median(pool[:, self.dims], axis=0)
        return self

    def __call__(self, x):
        z = np.asarray(x, dtype=np.float64)
        return (z[..., self.dims] > self.thresholds).astype(np.int64)


def all_binary_states(d):
    integers = np.arange(2 ** d, dtype=np.uint32)
    return ((integers[:, None] >> np.arange(d)) & 1).astype(np.int64)


class ExactMaxEnt:
    """Finite-state Ising / K-pairwise maximum-entropy model.

    The fitted V(K) is orthogonal to constant, K, and K(K-1)/2 to remove
    its redundancy with uniform field and uniform pairwise interactions.
    """

    def __init__(self, d, include_global, regularization=0.1):
        if not 3 <= d <= 12:
            raise ValueError("--features must be between 3 and 12")
        self.d = d
        self.include_global = include_global
        self.reg = regularization
        self.ii, self.jj = np.triu_indices(d, k=1)
        counts = np.arange(d + 1, dtype=np.float64)
        gauge = np.column_stack([np.ones(d + 1), counts, counts * (counts - 1) / 2])
        self.global_basis = null_space(gauge.T) if include_global else None
        self.states = all_binary_states(d)
        self.Xall = self.features(self.states)
        self.w = None

    def features(self, s):
        s = np.asarray(s, dtype=np.int64).reshape(-1, self.d)
        pairwise = s[:, self.ii] * s[:, self.jj]
        x = np.concatenate((s, pairwise), axis=1).astype(np.float64)
        if self.include_global:
            k = np.sum(s, axis=1)
            x = np.concatenate((x, self.global_basis[k]), axis=1)
        return x

    def fit(self, observed_states):
        empirical = self.features(observed_states).mean(axis=0)
        M = self.Xall
        reg = self.reg

        def obj(w):
            e = M @ w
            lz = logsumexp(e)
            probs = np.exp(e - lz)
            loss = lz - np.dot(empirical, w) + 0.5 * reg * np.dot(w, w)
            gradient = M.T @ probs - empirical + reg * w
            return float(loss), gradient

        r = minimize(obj, np.zeros(M.shape[1]), jac=True, method="L-BFGS-B",
                     options={"maxiter": 150, "ftol": 1e-9})
        if not r.success:
            print(f"  Warning: MaxEnt optimizer: {r.message}")
        self.w = r.x
        self.logZ = logsumexp(M @ self.w)
        return self

    def log_prob(self, s):
        return self.features(s) @ self.w - self.logZ


class CorrectnessEnergy:
    """Log-likelihood ratio of two class-conditional maximum-entropy models."""

    def __init__(self, d, global_term, reg):
        self.good = ExactMaxEnt(d, global_term, reg)
        self.bad = ExactMaxEnt(d, global_term, reg)
        self.scale = 1.0

    def fit(self, pos, neg):
        self.good.fit(pos)
        self.bad.fit(neg)
        z = np.concatenate([pos, neg], axis=0)
        raw = self._raw(z)
        self.scale = max(float(np.std(raw)), 1.0)
        return self

    def _raw(self, states):
        return self.good.log_prob(states) - self.bad.log_prob(states)

    def score(self, states):
        return self._raw(states) / self.scale


@__import__("contextlib").contextmanager
def inference():
    import torch
    with torch.inference_mode():
        yield


def last_hidden(model, ids, device, start_idx=None):
    """Hidden activations for continuation tokens (or last token)."""
    import torch
    with inference():
        output = model(input_ids=ids.to(device), use_cache=False,
                       output_hidden_states=True, return_dict=True)
        h = output.hidden_states[-1][0].float().cpu().numpy()
    if start_idx is None:
        return h[-1:]
    return h[start_idx:]


def get_calibration_hidden(model, tokenizer, calibration, device, rng):
    import torch
    positive, negative = [], []
    for k, q in enumerate(calibration, 1):
        pre = tokenizer(prompt_for(q), return_tensors="pt", add_special_tokens=False).input_ids
        for good in (True, False):
            val = q["answer"] if good else neg_answer(q["answer"], rng)
            # Intentionally use the identical prompt-token prefix for each class.
            suffix = tokenizer(" " + str(val) + "\n", return_tensors="pt",
                               add_special_tokens=False).input_ids
            # Exclude final newline for consistency with answer-token lookahead.
            xs = last_hidden(model, torch.cat([pre, suffix], 1), device,
                             start_idx=pre.shape[1])[:-1]
            if not len(xs):
                xs = last_hidden(model, torch.cat([pre, suffix], 1), device,
                                 start_idx=pre.shape[1])
            (positive if good else negative).extend(xs)
        if k % 10 == 0 or k == len(calibration):
            print(f"  calibration {k}/{len(calibration)}", flush=True)
    return np.asarray(positive), np.asarray(negative)


def token_generation(model, tok, prompt, method, features, pair, global_energy,
                     strength, top_k, new_tokens, device):
    """Changes the next token *during decoding*, not after the answer is generated.

    This straightforward prototype recomputes prefix states for every token,
    which is computationally expensive, especially on CPU.
    """
    import torch
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    start = ids.shape[1]
    changes = 0
    t0 = time.perf_counter()
    eos_ids = tok.eos_token_id
    if eos_ids is None:
        eos_ids = -1
    for _ in range(new_tokens):
        with inference():
            raw = model(input_ids=ids, use_cache=False, return_dict=True)
            logits = raw.logits[0, -1].float()
            candidates = torch.topk(logits, k=top_k)
            candidate_ids = candidates.indices
            baseline_token = int(candidate_ids[0])
            if method == "base":
                chosen = baseline_token
            else:
                # Evaluate the resulting hidden states after all candidate next tokens.
                # No access to gold answer at test time.
                expanded = ids.expand(top_k, -1)
                all_ids = torch.cat([expanded, candidate_ids.view(-1, 1)], dim=1)
                probe = model(input_ids=all_ids, use_cache=False,
                              output_hidden_states=True, return_dict=True)
                h = probe.hidden_states[-1][:, -1].float().cpu().numpy()
                s = features(h)
                correction = (pair if method == "pairwise" else global_energy).score(s)
                correction = np.clip(correction, -3.0, 3.0)
                adjusted = candidates.values.float().cpu().numpy() + strength * correction
                chosen = int(candidate_ids[int(np.argmax(adjusted))])
            if chosen != baseline_token:
                changes += 1
            ids = torch.cat((ids, torch.tensor([[chosen]], device=device)), dim=1)
            if chosen == eos_ids:
                break
            # Few-shot completion. Stop once a line ends.
            if "\n" in tok.decode(ids[0, start:], skip_special_tokens=True):
                break
    elapsed = time.perf_counter() - t0
    answer = tok.decode(ids[0, start:], skip_special_tokens=True)
    return {"text": answer, "number": extract_number(answer),
            "token_changes_vs_local_greedy": changes, "seconds": elapsed}


def extract_number(text):
    # Only use the first answer number: don't mistake a subsequent example for answer.
    hit = re.search(r"[-+]?\d+(?:\.\d+)?", text.split("\n")[0].strip())
    return float(hit.group()) if hit else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--calibration", type=int, default=48)
    p.add_argument("--questions", type=int, default=8)
    p.add_argument("--features", type=int, default=8)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=5)
    p.add_argument("--strength", type=float, default=0.8)
    p.add_argument("--regularization", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=121)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--output", default="qwen_kpairwise_results.json")
    args = p.parse_args()
    if args.calibration < 8 or args.questions < 1 or not 3 <= args.features <= 12:
        p.error("Need --calibration >= 8, --questions >= 1, 3 <= --features <= 12")
    if args.top_k < 2 or args.max_new_tokens < 1:
        p.error("Need --top-k >= 2 and --max-new-tokens >= 1")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install: python -m pip install torch transformers scipy numpy") from exc
    torch.set_num_threads(args.threads)
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    print(f"Loading {args.model} on {device} (frozen) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device).eval()
    model.requires_grad_(False)
    if args.top_k > model.config.vocab_size:
        p.error("top-k exceeds vocabulary size")
    print("Qwen parameters frozen. Only small MaxEnt statistics will be fitted.", flush=True)

    seen = set()
    cal = make_questions(args.calibration, rng, seen)
    test = make_questions(args.questions, rng, seen)
    print("Collecting labelled CALIBRATION hidden activations ...", flush=True)
    pos, neg = get_calibration_hidden(model, tok, cal, device, rng)
    if len(pos) < 2 or len(neg) < 2:
        raise RuntimeError("Calibration yielded too few activations")
    mapper = BinaryFeatures(args.features).fit(pos, neg)
    s_pos, s_neg = mapper(pos), mapper(neg)
    print(f"Fitting exact pairwise and K-pairwise energies on {2 ** args.features} possible states ...")
    pair = CorrectnessEnergy(args.features, False, args.regularization).fit(s_pos, s_neg)
    full = CorrectnessEnergy(args.features, True, args.regularization).fit(s_pos, s_neg)
    print(f"Selected hidden dimensions: {mapper.dims.tolist()}")
    print(f"Pairwise scale={pair.scale:.3f}; K-pairwise scale={full.scale:.3f}")
    rows = []
    counts = {mode: 0 for mode in ("base", "pairwise", "kpairwise")}
    totals = {mode: 0.0 for mode in counts}
    changes = {mode: 0 for mode in counts}

    for index, q in enumerate(test, 1):
        print(f"\n[{index}/{len(test)}] {q['question']}  truth={q['answer']}", flush=True)
        row = {"question": q["question"], "correct_answer": q["answer"], "outputs": {}}
        for mode in counts:
            result = token_generation(model, tok, prompt_for(q), mode,
                                      mapper, pair, full, args.strength, args.top_k,
                                      args.max_new_tokens, device)
            correct = result["number"] is not None and math.isclose(
                result["number"], q["answer"], abs_tol=1e-9)
            result["correct"] = bool(correct)
            row["outputs"][mode] = result
            counts[mode] += bool(correct)
            totals[mode] += result["seconds"]
            changes[mode] += result["token_changes_vs_local_greedy"]
            print(f"  {mode:9s}: {result['text']!r} parsed={result['number']} "
                  f"correct={correct} changed_tokens={result['token_changes_vs_local_greedy']} "
                  f"sec={result['seconds']:.1f}", flush=True)
        rows.append(row)

    print("\n========== RESULTS (held-out arithmetic) ==========")
    for mode in counts:
        print(f"{mode:9s} accuracy={counts[mode]}/{len(test)}="
              f"{counts[mode] / len(test):.1%} | total decoding time={totals[mode]:.1f}s "
              f"| token deviations={changes[mode]}")
    print("Difference KPAIRWISE - PAIRWISE:", counts["kpairwise"] - counts["pairwise"],
          "additional correctly solved questions")
    print("Caution: fitting uses labelled examples and lookahead costs extra compute.")
    report = {"arguments": vars(args), "model_frozen": True,
              "energy_trained_from_labelled_calibration": True,
              "selected_hidden_dims": mapper.dims.tolist(),
              "aggregate": {mode: {"correct": counts[mode], "total": len(test),
                                  "decode_seconds": totals[mode], "token_changes": changes[mode]}
                            for mode in counts}, "items": rows}
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
