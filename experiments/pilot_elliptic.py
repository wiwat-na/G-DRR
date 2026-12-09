"""P2 pilot on Elliptic: hard vs soft vs adaptive density re-ranking on top of BaggingPU.
Train steps 1-34 (tuning split 1-24 -> 25-34), test 35-49. PU labels: illicit nodes of the
window kept with probability c. lambda0 (incl. 0 = gate off) chosen on the tuning split
from PU labels only. Test truth (illicit vs licit) only for metrics.
Usage: python -I pilot_elliptic.py <elliptic_dir> <out_csv>
"""
import sys, time, os
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.decomposition import PCA
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import average_precision_score
from sklearn.neighbors import NearestNeighbors
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adaptive_floptics import AdaptiveFLOPTICS, rerank, rank01

D_DIR, OUT = sys.argv[1], sys.argv[2]
feat = pd.read_csv(f"{D_DIR}/elliptic_txs_features.csv", header=None)
cls = pd.read_csv(f"{D_DIR}/elliptic_txs_classes.csv")
y = feat[0].map(dict(zip(cls.txId, cls["class"].astype(str)))).values
t = feat[1].values
X = feat.iloc[:, 2:].values.astype(np.float32)
illicit = (y == "1")
labeled = (y != "unknown")
LAMS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]


def bagging_pu(Xtr, s, seed, n_bags=10):
    rng = np.random.default_rng(seed)
    P, U = np.where(s == 1)[0], np.where(s == 0)[0]
    models = []
    for b in range(n_bags):
        u = rng.choice(U, size=min(len(U), max(len(P), 2000)), replace=False)
        idx = np.r_[P, u]
        m = lgb.LGBMClassifier(n_estimators=100, num_leaves=15, verbose=-1, random_state=seed * 100 + b,
                               n_jobs=4, class_weight="balanced")
        m.fit(Xtr[idx], np.r_[np.ones(len(P)), np.zeros(len(u))])
        models.append(m)
    def predict(Xs):
        S = np.array([m.predict_proba(Xs)[:, 1] for m in models])
        return S.mean(0), S.std(0)
    return predict


def embed(Xfit, k):
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=0).fit(Xfit)
    pca = PCA(k, random_state=0).fit(qt.transform(Xfit))
    return lambda Z: pca.transform(qt.transform(Z))


def metrics(score, truth, base_score):
    K = max(1, int(round(0.01 * len(score))))
    top = np.argsort(-score)[:K]
    topb = np.argsort(-base_score)[:K]
    return dict(auprc=average_precision_score(truth, score),
                r1=truth[top].sum() / truth.sum(),
                lost1=int(truth[topb].sum() - truth[top].sum()))


rows = []
for c in [1.0, 0.1, 0.05, 0.01]:
    for seed in range(3):
        rng = np.random.default_rng(seed)
        keep = rng.uniform(size=len(y)) < c
        s_all = (illicit & keep).astype(int)
        # ---- tuning split: choose lambda0 per method with PU labels only ----
        tr_t, va_t = t <= 24, (t >= 25) & (t <= 34)
        pred = bagging_pu(X[tr_t], s_all[tr_t], seed)
        sv, sdv = pred(X[va_t])
        emb = embed(X[tr_t], 2)
        af = AdaptiveFLOPTICS(resolutions=(25, 50, 100), n_shifts=2, seed=seed).fit(emb(X[tr_t]))
        Dv, Uv, _ = af.density(emb(X[va_t]))
        pu_v = s_all[va_t]
        best = {}
        for mode, U in [("soft-D", None), ("adaptive-U", Uv), ("adaptive-bag", sdv)]:
            if pu_v.sum() == 0:
                best[mode] = 0.0; continue
            sc = {lam: average_precision_score(pu_v, rerank(sv, Dv, lam, U, "soft" if U is None else "adaptive")) for lam in LAMS}
            best[mode] = max(sc, key=sc.get)
        # ---- refit on full training window, score test ----
        tr, te = t <= 34, t >= 35
        t0 = time.time()
        pred = bagging_pu(X[tr], s_all[tr], seed)
        st, sdt = pred(X[te])
        emb = embed(X[tr], 2)
        Etr, Ete = emb(X[tr]), emb(X[te])
        t1 = time.time()
        af = AdaptiveFLOPTICS(resolutions=(25, 50, 100), n_shifts=2, seed=seed).fit(Etr)
        Dt, Ut, _ = af.density(Ete)
        t_af = time.time() - t1
        p0 = AdaptiveFLOPTICS(resolutions=(100,), n_shifts=1, seed=seed).fit(Etr)   # P0-like single grid
        _, _, core = p0.density(Ete)
        cov = core.mean()
        nn = NearestNeighbors(n_neighbors=50).fit(Etr)
        kd = -nn.kneighbors(Ete)[0][:, -1]                                           # higher = denser
        kcore = kd >= np.quantile(kd, 1 - cov)
        rnd = np.zeros(len(st), bool); rnd[rng.choice(len(st), int(cov * len(st)), replace=False)] = True
        variants = {
            "BagPU": rank01(st),
            "FL-hard (P0)": rerank(st, core.astype(float), 0, mode="hard"),
            "FL-soft core l=0.3 (P0)": rerank(st, core.astype(float), 0.3),
            "kNN-hard": rerank(st, kcore.astype(float), 0, mode="hard"),
            "random-hard": rerank(st, rnd.astype(float), 0, mode="hard"),
            "AFL soft-D l=0.3": rerank(st, Dt, 0.3),
            f"AFL soft-D tuned": rerank(st, Dt, best["soft-D"]),
            f"AFL adaptive-U tuned": rerank(st, Dt, best["adaptive-U"], Ut, "adaptive"),
            f"AFL adaptive-bag tuned": rerank(st, Dt, best["adaptive-bag"], sdt, "adaptive"),
        }
        m = labeled[te]
        truth = illicit[te][m].astype(int)
        base = variants["BagPU"][m]
        for name, sc in variants.items():
            r = metrics(sc[m], truth, base)
            r.update(c=c, seed=seed, method=name, n_pos_train=int(s_all[tr].sum()), core_cov=cov,
                     lam=best.get(name.split(" ")[1] if name.startswith("AFL") and "tuned" in name else "", np.nan),
                     mules_in_core=float(truth[core[m]].sum() / truth.sum()), afl_fit_s=t_af)
            rows.append(r)
        print(c, seed, "P", int(s_all[tr].sum()), "lams", best, flush=True)
pd.DataFrame(rows).to_csv(OUT, index=False)
df = pd.DataFrame(rows)
print(df.groupby(["c", "method"])[["auprc", "r1", "lost1"]].mean().round(4).to_string())
