"""G-DRR: gated density re-ranking (self-validated gate).
Defaults follow the revised rule chosen in the paper (Section 5.8): 2,000 paired replicates drawn from the same
sample used for selection. Pass out-of-fold scores of the SAME learner whose test scores you re-rank (e.g. 2-fold
bagging PU). choose_lambda(..., n_boot=100, max_unl=30_000) with naive out-of-fold scores reproduces the locked v1
rule (experiments/p2_grid.py). experiments/gate_v2.py has the fast sparse implementation and the other rules
(block, simultaneous, split) compared in the paper."""
import numpy as np
from scipy.stats import rankdata

LAMBDAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)


def graded_penalty(D, core_frac):
    """D' = clip((D - q) / (1 - q), 0, 1) with q = 1 - core_frac (Eq. 4)."""
    q = 1.0 - core_frac
    return np.clip((np.asarray(D, float) - q) / (1.0 - q), 0.0, 1.0)


def pu_average_precision(s, score):
    """Average precision of `score` with PU labels `s` (1 = labelled positive, 0 = unlabelled)."""
    o = np.argsort(-score); q = np.asarray(s)[o]; tp = np.cumsum(q)
    return float((tp[q == 1] / (np.flatnonzero(q == 1) + 1)).mean())


def choose_lambda(z, s, penalty, lambdas=LAMBDAS, n_boot=2000, max_unl=None, alpha=0.025, seed=0):
    """Self-validated gate (Algorithm 1).
    z: out-of-fold scores of a PU learner on the training window; s: PU labels; penalty: D' on the same entities.
    Returns (lambda, info). lambda = 0 means the gate is closed. Uses no test labels."""
    s = np.asarray(s).astype(int); rz = rankdata(z) / len(z); d = np.asarray(penalty, float)
    if s.sum() < 2:
        return 0.0, dict(gate=0, lam_best=0.0, gain_lo=float("nan"))
    ap = {l: pu_average_precision(s, rz - l * d) for l in lambdas}
    lb = max(ap, key=ap.get)
    if lb == 0.0:
        return 0.0, dict(gate=0, lam_best=0.0, gain_lo=0.0)
    rng = np.random.default_rng(seed)
    P, U = np.flatnonzero(s == 1), np.flatnonzero(s == 0)
    gains = []
    for _ in range(n_boot):
        ib = np.concatenate([rng.choice(P, len(P)), rng.choice(U, len(U) if max_unl is None else min(len(U), max_unl))])
        gains.append(pu_average_precision(s[ib], rz[ib] - lb * d[ib]) - pu_average_precision(s[ib], rz[ib]))
    lo = float(np.quantile(gains, alpha))
    return (lb if lo > 0 else 0.0), dict(gate=int(lo > 0), lam_best=lb, gain_lo=lo)


def rerank(test_scores, test_penalty, lam):
    """s'(x) = rank(f(x)) - lambda * D'(x) (Eq. 2); returns the input scores unchanged when lambda = 0."""
    if lam == 0 or not np.any(test_penalty):
        return np.asarray(test_scores)
    return rankdata(test_scores) / len(test_scores) - lam * np.asarray(test_penalty)
