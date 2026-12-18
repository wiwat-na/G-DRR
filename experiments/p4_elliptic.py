"""ROUND 3 copy of p3_elliptic.py: MULE_LEARNER=lr swaps every fit for lr_learner.lr_fit_predict."""
"""PROTOCOL_v3.1 copy of elliptic_gate_compare.py (frozen under v2): adds the _diag row, delay/seed env, resume.
Revision: gate comparison on Elliptic (setup copied from elliptic_gated.py); bootstrap blocks = time steps.

Original header: P2 on Elliptic with the LOCKED v1 gate (same rule as p2_grid.py): BaggingPU + Naive, graded-core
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
from diag_v31 import label_diag
from gate_v2 import all_gates
import os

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


if os.environ.get("MULE_LEARNER") == "lr":   # ROUND 3 (PLAN_round3_2026-12-12): C = 0.1 fixed (no tuning, as LightGBM)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from lr_learner import lr_fit_predict as fit_predict
    print("learner: logistic regression", flush=True)

def rankpct(x):
    return rankdata(x) / len(x)

def ap_pu(yy, s):
    o = np.argsort(-s); q = yy[o]; tp = np.cumsum(q)
    return float((tp[q == 1] / (np.flatnonzero(q == 1) + 1)).mean())

def metrics(score):
    s = score[mte]; o = np.argsort(-s); out = dict(auprc=average_precision_score(yte, s), n_pos=int(yte.sum()), n_cand=len(s))
    for b in (0.001, 0.005, 0.01, 0.05):
        k = max(1, int(round(b * len(s)))); tp = int(yte[o[:k]].sum())
        out.update({f"tp_at_{b * 100:g}pct": tp, f"p_at_{b * 100:g}pct": tp / k, f"r_at_{b * 100:g}pct": tp / max(1, yte.sum())})
    return out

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

OUTD = OUT.replace(".csv", "_decisions.csv")
B_BOOT = int(os.environ.get("MULE_BOOT", 2000))
print("graded coverage train", round(float((D_tr > 0).mean()), 4), "test", round(float((D_te > 0).mean()), 4), flush=True)
rows, drows = [], []
DONE = set()
if "resume" in sys.argv and os.path.exists(OUTD):
    _o = pd.read_csv(OUTD); DONE = set(map(tuple, _o[["delay_days", "c", "seed"]].drop_duplicates().values))
    drows = _o.to_dict("records"); rows = [r for r in pd.read_csv(OUT).to_dict("records") if (r["delay_days"], r["c"], r["seed"]) in DONE]
pos = np.flatnonzero(ytr)
for d_, c, seed in itertools.product([int(x) for x in os.environ.get("MULE_DELAYS", "0,1,2").split(",")], (1.0, 0.1, 0.05, 0.01), range(int(os.environ.get("MULE_NSEED", 5)))):
    if (d_, c, seed) in DONE:
        continue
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
    r2 = np.random.default_rng(777 + 1000 * seed + int(100 * c) + 7 * d_); zb = np.zeros(len(s))
    for k in range(2):
        trn = np.flatnonzero(fold != k); tst = np.flatnonzero(fold == k); L = trn[s[trn] == 1]; Uk = trn[s[trn] == 0]
        for b in range(3):
            nb = r2.choice(Uk, min(len(Uk), max(20 * len(L), 20_000)), replace=False); ib = np.concatenate([L, nb])
            zb[tst] += rankpct(fit_predict(Xtr[ib], np.r_[np.ones(len(L)), np.zeros(len(nb))], Xtr[tst], seed * 10 + 5 + 3 * k + b, balanced=False)) / 3
    info = dict(delay_days=d_, c=c, seed=seed, n_labelled=len(lab))
    drows.append(dict(info, source="-", gate="_diag", **label_diag(s, D_tr)))   # v3.1
    for nm, v in (("BaggingPU", sc), ("Naive", sc_nv)):
        for l in LAMS:
            rows.append(dict(info, learner=nm, lam=l, **metrics(v if l == 0 else rankpct(v) - l * D_te)))
    for srcn, zz in (("naive", z), ("bag", zb)):
        dec, curve = all_gates(zz, s, D_tr, tt, 30_000 + 1000 * seed + int(100 * c) + 7 * d_, B=B_BOOT)
        for gname, (lam, g) in dec.items():
            drows.append(dict(info, source=srcn, gate=gname, lam=lam, open=int(lam > 0), **g))
        drows.append(dict(info, source=srcn, gate="_pu_curve", **{f"pu_gain_{l}": v for l, v in curve.items()}))
    pd.DataFrame(rows).to_csv(OUT, index=False); pd.DataFrame(drows).to_csv(OUTD, index=False)
    print(d_, c, seed, {(r["source"], r["gate"]): r.get("lam") for r in drows[-14:]}, flush=True)
print("done")
