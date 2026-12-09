"""SMR-FLOPTICS (sparse multi-resolution FLOPTICS) density scorer. Same code as experiments/adaptive_floptics.py (locked name kept there for the SHA-256 manifest).

Differences from floptics.py (P0):
  * sparse grid: non-empty bins found with np.unique(axis=0), so any dimension d works
    (B**d is never materialised; floptics.py overflows int64 at d >= 10 with B = 100)
  * multi-resolution: bins per axis in `resolutions`, each with `n_shifts` random grid shifts
  * adaptive MinPts per resolution: the weighted-count quantile that leaves `core_frac`
    of training points in core bins (P0's label-free coverage rule, made continuous)
  * continuous density score D(x) in [0, 1] (mean over resolutions/shifts of the rank of the
    weighted neighbourhood count) and its spread U_D(x) across resolutions/shifts
  * soft, uncertainty-aware re-ranking s' = rank(s) - lambda(x) * D(x)
Everything is fitted on training-window features only, without labels.
"""
import numpy as np
from scipy.spatial import cKDTree


def rank01(v):
    r = np.empty(len(v))
    r[np.argsort(v, kind="stable")] = np.arange(1, len(v) + 1)
    return r / len(v)


class _Grid:
    def __init__(self, B, shift, lo, hi, eps):
        self.B, self.shift, self.lo, self.hi, self.eps = B, shift, lo, hi, eps

    def coords(self, X):
        z = (X - self.lo) / np.maximum(self.hi - self.lo, 1e-12) * self.B + self.shift
        return np.clip(np.floor(z), -1, self.B).astype(np.int32)

    def fit(self, X):
        G = self.coords(X)
        self.bins, cnt = np.unique(G, axis=0, return_counts=True)
        self.tree = cKDTree(self.bins.astype(float))
        neigh = self.tree.query_ball_point(self.bins.astype(float), r=self.eps)
        self.wcount = np.array([cnt[nb].sum() for nb in neigh], float)  # weighted |N_eps(b)|
        return self

    def score(self, X):
        """Weighted neighbourhood count of the bin each point falls in (0 if outside all bins)."""
        G = self.coords(X).astype(float)
        d, j = self.tree.query(G, k=1)
        out = self.wcount[j].copy()
        out[d > self.eps] = 0.0
        return out


class AdaptiveFLOPTICS:
    def __init__(self, resolutions=(25, 50, 100), n_shifts=2, eps=1.0, core_frac=0.2, seed=0):
        self.resolutions, self.n_shifts, self.eps = resolutions, n_shifts, eps
        self.core_frac, self.seed = core_frac, seed

    def fit(self, X):
        X = np.asarray(X, float)
        rng = np.random.default_rng(self.seed)
        lo, hi = X.min(0), X.max(0)
        self.grids_, self.minpts_, self.ref_ = [], [], []
        for B in self.resolutions:
            for s in range(self.n_shifts):
                shift = 0.0 if s == 0 else rng.uniform(0, 1, X.shape[1])
                g = _Grid(B, shift, lo, hi, self.eps).fit(X)
                w = g.score(X)
                self.grids_.append(g)
                # adaptive MinPts: smallest count that keeps core_frac of training points in core
                self.minpts_.append(np.quantile(w, 1 - self.core_frac))
                self.ref_.append(np.sort(w))
        return self

    def density(self, X):
        """D(x): mean over grids of the training-distribution rank of x's neighbourhood count.
        U(x): std of those ranks over grids. core(x): majority vote of w >= MinPts."""
        X = np.asarray(X, float)
        R, C = [], []
        for g, ref, mp in zip(self.grids_, self.ref_, self.minpts_):
            w = g.score(X)
            R.append(np.searchsorted(ref, w, side="right") / len(ref))
            C.append(w >= mp)
        R, C = np.array(R), np.array(C)
        return R.mean(0), R.std(0), C.mean(0) >= 0.5


def rerank(score, D, lam0, U=None, mode="soft"):
    """mode: 'hard' (core below all), 'soft' (fixed lambda), 'adaptive' (lambda * (1 - u))."""
    rho = rank01(score)
    if mode == "hard":
        return rho - 10.0 * D            # D is a 0/1 core indicator here
    if mode == "soft" or U is None:
        return rho - lam0 * D
    u = U / max(U.max(), 1e-12)
    return rho - lam0 * (1 - u) * D

SMRFLOPTICS = AdaptiveFLOPTICS  # name used in the paper
