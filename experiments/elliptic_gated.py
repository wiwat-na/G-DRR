"""P2 on Elliptic with the LOCKED v1 gate (same rule as p2_grid.py): BaggingPU + Naive, graded-core
Adaptive FLOPTICS penalty on PCA-2, lambda chosen from OOF naive PU-AP on the training window with a
bootstrap CI gate. Train steps 1-34, test 35-49. Delay d in {0,1,2} time steps (exponential, mean d),
c in {1,5,10,100}%, 5 seeds. Test truth: labelled test nodes (illicit vs licit) only.
Usage: python -I elliptic_gated.py <elliptic_dir> <code_dir> <out_csv>
"""
import sys, itertools, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.decomposition import PCA
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import average_precision_score
from scipy.stats import rankdata
E, CODE, OUT = sys.argv[1:4]
sys.path.insert(0, CODE)
from adaptive_floptics import AdaptiveFLOPTICS
from floptics import FLOPTICS

feat = pd.read_csv(f"{E}/elliptic_txs_features.csv", header=None)
cls = pd.read_csv(f"{E}/elliptic_txs_classes.csv")
y = feat[0].map(dict(zip(cls.txId, cls["class"].astype(str)))).values
t = feat[1].values; X = feat.iloc[:, 2:].values.astype(np.float32)
ill = y == "1"; labd = y != "unknown"
TR, TE = t <= 34, t >= 35
Xtr, Xte = X[TR], X[TE]; ytr = ill[TR]; tt = t[TR]
mte = labd[TE]; yte = ill[TE][mte].astype(int)
P = dict(objective="binary", learning_rate=0.1, num_leaves=63, min_child_samples=5, feature_fraction=0.8,
         bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4)
LAMS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)

def fit_predict(Xa, ya, Xp, seed, balanced=True, raw=False):
    w = np.where(ya == 1, (ya == 0).sum() / max(1, ya.sum()), 1.0) if balanced else None
    return lgb.train({**P, "seed": seed}, lgb.Dataset(Xa, ya, weight=w), 200).predict(Xp, raw_score=raw)

def rankpct(x):
    return rankdata(x) / len(x)

def ap_pu(yy, s):
    o = np.argsort(-s); q = yy[o]; tp = np.cumsum(q)
    return float((tp[q == 1] / (np.flatnonzero(q == 1) + 1)).mean())

def metrics(score):
    s = score[mte]; o = np.argsort(-s); k1 = max(1, int(0.01 * len(s)))
    return dict(auprc=average_precision_score(yte, s), tp_at_1pct=int(yte[o[:k1]].sum()))

# label-free embedding and density (training window only)
qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=0).fit(Xtr)
pca = PCA(2, random_state=0).fit(qt.transform(Xtr))
Ztr, Zte = pca.transform(qt.transform(Xtr)), pca.transform(qt.transform(Xte))
for MP in (20000, 10000, 5000, 2000, 1000, 500, 200, 100):            # P0 MinPts rule
    fl = FLOPTICS(bin_size=100, min_pts=MP, eps=1.0, weighted=True).fit(Ztr)
    if (fl.labels_ >= 0).mean() >= 0.2:
        break
core_tr = fl.labels_ >= 0; core_te = fl.predict(Zte) >= 0; CF = float(core_tr.mean())
t0 = time.time()
AF = AdaptiveFLOPTICS(resolutions=(25, 50, 100), n_shifts=2, eps=1.0, core_frac=CF, seed=0).fit(Ztr)
q = 1 - CF
D_tr = np.clip((AF.density(Ztr)[0] - q) / (1 - q), 0, 1); D_te = np.clip((AF.density(Zte)[0] - q) / (1 - q), 0, 1)
AF_TIME = time.time() - t0
print("MinPts", MP, "core", round(CF, 3), "test illicit in P0 core", round(yte[core_te[mte]].sum() / yte.sum(), 3), flush=True)

def choose_lambda(z, s, seed, c, d_):
    rr = np.random.default_rng(20_000 + seed * 100 + int(100 * c) + 7 * d_)
    rz = rankpct(z); d = D_tr
    if s.sum() < 2:
        return 0.0, dict(gate=0, lam_best=0.0, gain_lo=np.nan)
    ap = {l: ap_pu(s, rz - l * d) for l in LAMS}; lb = max(ap, key=ap.get)
    if lb == 0.0:
        return 0.0, dict(gate=0, lam_best=0.0, gain_lo=0.0)
    P_, U_ = np.flatnonzero(s == 1), np.flatnonzero(s == 0); gains = []
    for b in range(100):
        ib = np.concatenate([rr.choice(P_, len(P_)), rr.choice(U_, min(len(U_), 30_000))])
        gains.append(ap_pu(s[ib], rz[ib] - lb * d[ib]) - ap_pu(s[ib], rz[ib]))
    lo = float(np.quantile(gains, 0.025))
    return (lb if lo > 0 else 0.0), dict(gate=int(lo > 0), lam_best=lb, gain_lo=lo)

rows = []
pos = np.flatnonzero(ytr)
for d_, c, seed in itertools.product((0, 1, 2), (1.0, 0.1, 0.05, 0.01), range(5)):
    rng = np.random.default_rng(1000 * seed + int(100 * c) + 7 * d_)
    delay = rng.exponential(d_, len(pos)) if d_ > 0 else np.zeros(len(pos))
    disc = pos[tt[pos] + delay <= 34]
    lab = disc[rng.random(len(disc)) < c] if c < 1 else disc
    if len(lab) < 5:
        lab = rng.choice(disc, 5, replace=False)
    s = np.zeros(len(ytr), int); s[lab] = 1
    U = np.flatnonzero(s == 0)
    fold = rng.integers(0, 2, len(s)); z = np.zeros(len(s))
    for k in range(2):
        trn = np.flatnonzero(fold != k); tst = np.flatnonzero(fold == k)
        z[tst] = fit_predict(Xtr[trn], s[trn], Xtr[tst], seed * 10 + k, raw=True)
    sc_nv = fit_predict(Xtr, s, Xte, seed)
    sc = np.zeros(len(Xte))
    for k in range(3):
        nb = rng.choice(U, min(len(U), max(20 * len(lab), 20_000)), replace=False); ib = np.concatenate([lab, nb])
        sc += fit_predict(Xtr[ib], np.r_[np.ones(len(lab)), np.zeros(len(nb))], Xte, seed * 10 + k, balanced=False) / 3
    lam, g = choose_lambda(z, s, seed, c, d_)
    info = dict(delay_days=d_, c=c, seed=seed, n_labelled=len(lab), core_frac=CF, af_time_s=AF_TIME, **g)
    base = metrics(sc)
    var = {"BaggingPU": sc, "Naive": sc_nv, "BaggingPU+InvFL-filter": np.where(core_te, sc - 10, sc),
           "BaggingPU+InvFL-soft0.3": rankpct(sc) - 0.3 * core_te, "BaggingPU+AFL-softD0.3": rankpct(sc) - 0.3 * D_te,
           "BaggingPU+AFL-gated": sc if lam == 0 else rankpct(sc) - lam * D_te,
           "Naive+AFL-gated": sc_nv if lam == 0 else rankpct(sc_nv) - lam * D_te}
    for m, v in var.items():
        r = metrics(v); rows.append(dict(model=m, eval="all", **info, auprc=r["auprc"], tp_at_1pct=r["tp_at_1pct"],
                                         lost_tp_at_1pct=base["tp_at_1pct"] - r["tp_at_1pct"] if m.startswith("BaggingPU+") else np.nan))
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(d_, c, seed, "nL", len(lab), "lam", lam, "bag", round(base["auprc"], 4), "gated", round(rows[-2]["auprc"], 4), "hard", round(rows[-5]["auprc"], 4), flush=True)
print("done")
