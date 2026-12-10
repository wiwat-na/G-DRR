"""Gate variants for the revision (reviewer points 1, 3, 4, 8).

All variants decide lambda from training-window PU data only:
  z     : out-of-fold score of training candidates (naive or bagging PU)
  s     : PU labels of the same candidates (1 = labelled)
  D     : graded density penalty in [0, 1]
  block : block id of each candidate (graph community, time step, or arange(n) for iid)

Variants (alpha is one-sided, as in v1: 0.025)
  argmax   : lambda = argmax PU-AP, no confidence bound (plain validation-based selection)
  v1       : locked v1 rule (argmax, iid percentile bootstrap, 100 replicates, unlabelled capped at 30,000)
  iid      : argmax + iid percentile bootstrap, B replicates, same sample as the selection step
  block    : argmax + block percentile bootstrap, B replicates
  simul    : block bootstrap, simultaneous (max-t) lower bounds for every lambda > 0; the gate opens with the
             lambda of largest estimated gain among those whose simultaneous bound is > 0
  split    : blocks split at random into halves A/B; lambda = argmax on A, confirmed on B by a block bootstrap
             lower bound of its gain (selection and confirmation on disjoint data)
Weighted AP: a bootstrap replicate is a vector of non-negative integer weights; AP is computed on the fixed
ordering of each lambda, so no re-sorting is needed per replicate.
"""
import numpy as np
import scipy.sparse as sps

LAMS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)


def rankpct(x):
    return (np.argsort(np.argsort(x, kind="stable"), kind="stable") + 1) / len(x)


def ap_pu(y, s):
    o = np.argsort(-s, kind="stable"); yy = y[o]; tp = np.cumsum(yy)
    return float((tp[yy == 1] / (np.flatnonzero(yy == 1) + 1)).mean())


def wap(y_sorted, W):
    """Weighted AP for many replicates. y_sorted: labels in score order (n,); W: (B, n) weights in that order."""
    tp = np.cumsum(W * y_sorted, axis=1)
    nn = np.cumsum(W, axis=1)
    prec = np.divide(tp, nn, out=np.zeros_like(tp), where=nn > 0)
    npos = (W * y_sorted).sum(1)
    return np.divide((prec * W * y_sorted).sum(1), npos, out=np.full(len(W), np.nan), where=npos > 0)


class Gate:
    def __init__(self, z, s, D, block, rng, B=2000, chunk=100, alpha=0.025):
        self.y = np.asarray(s, float); self.rz = rankpct(np.asarray(z)); self.D = np.asarray(D, float)
        _, self.blk = np.unique(block, return_inverse=True); self.nb = self.blk.max() + 1
        self.rng, self.B, self.chunk, self.alpha = rng, B, chunk, alpha
        self.order = {l: np.argsort(-(self.rz - l * self.D), kind="stable") for l in LAMS}
        self.ap = {l: ap_pu(self.y, self.rz - l * self.D) for l in LAMS}

    def _boot(self, rows, lams=LAMS):
        """Paired block bootstrap of PU-AP for every lambda on the subset `rows`: blocks of `rows` are drawn with
        replacement and every point gets its block's draw count as weight. Returns (B, len(lams)).
        AP only needs the cumulative weight above each positive, so with the ranking fixed it is a sparse
        (positives x blocks) matrix times the (blocks x replicates) count matrix."""
        n = len(self.y)
        mask = np.zeros(n, bool); mask[rows] = True
        ub = np.unique(self.blk[rows])
        cnt = np.zeros((self.nb, self.B), np.float32)
        for b in range(self.B):
            cnt[ub, b] = np.bincount(self.rng.integers(0, len(ub), len(ub)), minlength=len(ub))
        out = []
        for l in lams:
            o = self.order[l][mask[self.order[l]]]                    # ranking restricted to rows
            yo, bo = self.y[o], self.blk[o]
            r = np.flatnonzero(yo == 1)
            seg = np.searchsorted(r, np.arange(len(o)))               # positive whose prefix first contains j
            keep = seg < len(r)
            S = sps.csr_matrix((np.ones(keep.sum(), np.float32), (seg[keep], bo[keep])), shape=(len(r), self.nb))
            N = np.cumsum(S @ cnt, axis=0)                            # (positives, B) weight ranked at or above
            wp = cnt[bo[r]]                                           # (positives, B) weight of each positive
            TP = np.cumsum(wp, axis=0)
            num = (wp * np.divide(TP, N, out=np.zeros_like(TP), where=N > 0)).sum(0)
            den = wp.sum(0)
            out.append(np.divide(num, den, out=np.full(self.B, np.nan, np.float32), where=den > 0))
        return np.stack(out, 1).astype(float)

    def _ap_rows(self, rows):
        return {l: ap_pu(self.y[rows], self.rz[rows] - l * self.D[rows]) for l in LAMS}

    def argmax(self):
        lb = max(self.ap, key=self.ap.get)
        return lb, dict(gain=self.ap[lb] - self.ap[0.0])

    def percentile(self):
        lb, info = self.argmax()
        if lb == 0.0 or self.y.sum() < 2:
            return 0.0, dict(info, lo=0.0)
        bs = self._boot(np.arange(len(self.y)), lams=(0.0, lb))
        g = bs[:, 1] - bs[:, 0]; g = g[np.isfinite(g)]
        lo = float(np.quantile(g, self.alpha)) if len(g) else -np.inf
        return (lb if lo > 0 else 0.0), dict(info, lo=lo)

    def simul(self):
        if self.y.sum() < 2:
            return 0.0, dict(lo=0.0, lam_hat=0.0)
        bs = self._boot(np.arange(len(self.y)))
        ok = np.isfinite(bs).all(1); bs = bs[ok]
        G = bs[:, 1:] - bs[:, [0]]                                     # replicate gains, lambda > 0
        g = np.array([self.ap[l] - self.ap[0.0] for l in LAMS[1:]])
        se = G.std(0, ddof=1); se[se <= 0] = np.inf
        T = ((G - g) / se).max(1)                                       # max-t over lambdas (one-sided)
        crit = float(np.quantile(T, 1 - self.alpha))
        lo = g - crit * se
        okl = np.flatnonzero(lo > 0)
        if len(okl) == 0:
            return 0.0, dict(lo=float(lo.max()), lam_hat=LAMS[1 + int(np.argmax(g))], crit=crit)
        j = okl[np.argmax(g[okl])]
        return LAMS[1 + j], dict(lo=float(lo[j]), lam_hat=LAMS[1 + int(np.argmax(g))], crit=crit)

    def split(self):
        ub = np.unique(self.blk)
        half = self.rng.random(len(ub)) < 0.5
        inA = np.isin(self.blk, ub[half])
        A, Bi = np.flatnonzero(inA), np.flatnonzero(~inA)
        if self.y[A].sum() < 2 or self.y[Bi].sum() < 2:
            return 0.0, dict(lo=0.0, lam_A=0.0)
        apA = self._ap_rows(A)
        la = max(apA, key=apA.get)
        if la == 0.0:
            return 0.0, dict(lo=0.0, lam_A=0.0)
        bs = self._boot(Bi, lams=(0.0, la))
        g = bs[:, 1] - bs[:, 0]; g = g[np.isfinite(g)]
        lo = float(np.quantile(g, self.alpha)) if len(g) else -np.inf
        return (la if lo > 0 else 0.0), dict(lo=lo, lam_A=la)


def v1_rule(z, s, D, rr):
    """The locked v1 decision, re-implemented on already-subsampled arrays (z, s, D)."""
    y = np.asarray(s); rz = rankpct(z)
    if y.sum() < 2:
        return 0.0, dict(lo=float("nan"))
    ap = {l: ap_pu(y, rz - l * D) for l in LAMS}
    lb = max(ap, key=ap.get)
    if lb == 0.0:
        return 0.0, dict(lo=0.0)
    P_, U_ = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    gains = []
    for b in range(100):
        ib = np.concatenate([rr.choice(P_, len(P_)), rr.choice(U_, min(len(U_), 30_000))])
        gains.append(ap_pu(y[ib], rz[ib] - lb * D[ib]) - ap_pu(y[ib], rz[ib]))
    lo = float(np.quantile(gains, 0.025))
    return (lb if lo > 0 else 0.0), dict(lo=lo)


def all_gates(z, s, D, block, seed, B=2000):
    """Every variant on one OOF score. Returns {name: (lambda, info)} and the PU-AP gain curve."""
    out = {}
    out["v1"] = v1_rule(z, s, D, np.random.default_rng(seed))
    g = Gate(z, s, D, np.arange(len(s)), np.random.default_rng(seed + 1), B=B)
    out["argmax"] = g.argmax()
    out["iid"] = g.percentile()
    gb = Gate(z, s, D, block, np.random.default_rng(seed + 2), B=B)
    out["block"] = gb.percentile()
    out["simul"] = gb.simul()
    out["split"] = gb.split()
    curve = {l: g.ap[l] - g.ap[0.0] for l in LAMS}
    return out, curve


def sar_relabel(disc, c, weight, rng, min_lab=5):
    """Selected-at-random labelling for the robustness test (reviewer point 2): a discovered positive v is labelled
    with probability min(1, c * w_v), w = weight / mean(weight), instead of the constant c. c = 1 is unchanged."""
    if c >= 1:
        return disc
    w = np.asarray(weight, float); w = w / w.mean()
    lab = disc[rng.random(len(disc)) < np.minimum(1.0, c * w)]
    if len(lab) < min_lab:
        lab = rng.choice(disc, min_lab, replace=False, p=w / w.sum())
    return lab


def sar_weight(kind, activity, density):
    """activity: busy positives are found first (rank of transaction count). sparse: positives outside the dense core
    are found first (1 - graded density), which favours the filter and is the adverse case for the gate."""
    from scipy.stats import rankdata
    if kind == "activity":
        return rankdata(activity) / len(activity)
    if kind == "sparse":
        return 1.0 - np.asarray(density) + 0.05
    raise ValueError(kind)
