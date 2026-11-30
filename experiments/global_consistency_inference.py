"""Global consistency at inference for a frozen local pairwise sequence model.

The true binary sequence has exactly K positive states and local pair interactions.
The frozen model only scores observations and adjacent pairs. The inference
variants differ ONLY by a global cardinality term applied during decoding.

Requires numpy. Run: python global_consistency_inference.py
"""

from itertools import combinations
import numpy as np

RNG = np.random.default_rng(20261120)
N_BITS = 16
K_TRUE = 8
N_TEST = 8000
J = 0.35
SIGMA = 1.15


def sample_truth(n_samples, n_bits=N_BITS, k=K_TRUE, coupling=J):
    combinations_matrix = np.array(list(combinations(range(n_bits), k)))
    states = -np.ones((len(combinations_matrix), n_bits), dtype=np.int8)
    states[np.arange(len(states))[:, None], combinations_matrix] = +1
    score = coupling * np.sum(states[:, :-1] * states[:, 1:], axis=1)
    weights = np.exp(score - np.max(score))
    weights /= weights.sum()
    indices = RNG.choice(len(states), size=n_samples, p=weights)
    return states[indices]


def decode(z, coupling=J, sigma=SIGMA, expected_k=None, strength=0.0, hard=False):
    """Batched Viterbi for local energy plus global cardinality penalty.

    score(y) = sum_i z_i * y_i / sigma^2
             + J * sum_i y_i*y_(i+1)
             - strength * (number_of_positive_bits - expected_k)^2.
    If hard=True, require exactly expected_k positive bits.
    """
    n_examples, n_bits = z.shape
    neg = -1.0e30
    prev = np.full((n_examples, n_bits + 1, 2), neg)
    field = z / (sigma**2)
    prev[:, 0, 0] = -field[:, 0]
    prev[:, 1, 1] = +field[:, 0]
    back = np.zeros((n_bits, n_examples, n_bits + 1, 2), dtype=np.int8)
    spins = np.array([-1, +1])
    for i in range(1, n_bits):
        new = np.full_like(prev, neg)
        for k in range(i + 2):
            for current in range(2):
                previous_k = k - current
                if previous_k < 0 or previous_k > i:
                    continue
                candidates = prev[:, previous_k, :] + coupling * spins[current] * spins
                best_previous = np.argmax(candidates, axis=1)
                new[:, k, current] = (
                    candidates[np.arange(n_examples), best_previous] + field[:, i] * spins[current]
                )
                back[i, :, k, current] = best_previous
        prev = new

    if expected_k is not None:
        if hard:
            terminal = prev[:, expected_k, :]
            last_state = np.argmax(terminal, axis=1)
            last_k = np.full(n_examples, expected_k, dtype=int)
        else:
            penalty = strength * (np.arange(n_bits + 1) - expected_k)**2
            final = prev - penalty[None, :, None]
            best = np.argmax(final.reshape(n_examples, -1), axis=1)
            last_k, last_state = best // 2, best % 2
    else:
        best = np.argmax(prev.reshape(n_examples, -1), axis=1)
        last_k, last_state = best // 2, best % 2

    predicted = np.empty((n_examples, n_bits), dtype=np.int8)
    rows = np.arange(n_examples)
    for i in range(n_bits - 1, -1, -1):
        predicted[:, i] = spins[last_state]
        if i > 0:
            previous_state = back[i, rows, last_k, last_state]
            last_k -= last_state
            last_state = previous_state
    return predicted


def evaluate(truth, pred):
    return {
        "bit_acc": np.mean(truth == pred),
        "exact_acc": np.mean(np.all(truth == pred, axis=1)),
        "count_ok": np.mean(np.sum(pred == +1, axis=1) == K_TRUE),
        "avg_count": np.mean(np.sum(pred == +1, axis=1)),
    }


def sample_truth_without_global_constraint(n_samples, n_bits=N_BITS, coupling=J):
    """Samples an Ising-chain prior WITHOUT any cardinality restriction."""
    choices = np.arange(2**n_bits, dtype=np.uint32)
    states = ((choices[:, None] >> np.arange(n_bits)) & 1).astype(np.int8)*2 - 1
    score = coupling * np.sum(states[:, :-1] * states[:, 1:], axis=1)
    weights = np.exp(score - score.max())
    weights /= weights.sum()
    return states[RNG.choice(len(states), size=n_samples, p=weights)]


def negative_control():
    truth = sample_truth_without_global_constraint(N_TEST)
    observations = truth + RNG.normal(0.0, SIGMA, size=truth.shape)
    print("\nNegative control: there is NO true global count constraint, but inference incorrectly assumes K=8.")
    print(f"{'METHOD':38s} {'BIT ACC':>10s} {'EXACT ACC':>10s}")
    for name, config in [
        ("Frozen model, standard MAP", dict(expected_k=None)),
        ("False global constraint K=8", dict(expected_k=8, hard=True)),
    ]:
        p = decode(observations, **config)
        print(f"{name:38s} {np.mean(p==truth)*100:9.2f}% {np.mean(np.all(p==truth,axis=1))*100:9.2f}%")


def main():
    truth = sample_truth(N_TEST)
    observations = truth + RNG.normal(0.0, SIGMA, size=truth.shape)
    methods = {
        "Frozen model, standard MAP": dict(expected_k=None),
        "Global soft penalty, lambda=0.5": dict(expected_k=K_TRUE, strength=0.5),
        "Global soft penalty, lambda=1": dict(expected_k=K_TRUE, strength=1),
        "Global soft penalty, lambda=2": dict(expected_k=K_TRUE, strength=2),
        "Correct global constraint (hard)": dict(expected_k=K_TRUE, hard=True),
        "Wrong global constraint (K+2)": dict(expected_k=K_TRUE + 2, hard=True),
    }
    print(f"n={N_BITS}; true K={K_TRUE}; J={J}; sigma={SIGMA}; trials={N_TEST}; seed=20261120")
    print("All methods use identical local model and identical noisy observations.")
    print(f"{'METHOD':38s} {'BIT ACC':>10s} {'EXACT ACC':>10s} {'VALID K':>10s} {'MEAN K':>10s}")
    scores = {}
    for name, config in methods.items():
        predicted = decode(observations, **config)
        res = evaluate(truth, predicted)
        scores[name] = res
        print(f"{name:38s} {res['bit_acc']*100:9.2f}% {res['exact_acc']*100:9.2f}% {res['count_ok']*100:9.2f}% {res['avg_count']:10.2f}")
    negative_control()
    return scores


if __name__ == '__main__':
    main()
