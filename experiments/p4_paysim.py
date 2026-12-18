"""ROUND 3 copy of p3_paysim.py: MULE_LEARNER=lr swaps every fit for lr_learner.lr_fit_predict."""
"""PROTOCOL_v3.1 copy of p2_paysim_gate_compare.py (frozen under v2): adds the _diag row only.
Revision: gate comparison on PaySim (setup copied from p2_paysim_grid.py). Blocks for the bootstrap are
single accounts: PaySim origin accounts almost never repeat, so destination accounts share no counterparties.

Original header: PaySim grid: same PU methods / scenarios as 08_main_grid.py (delay in hours: 0/24/48 = 0/1/2 days).
usage: python 11_paysim_grid.py [bal|nobal] [n_seeds] [tuned]"""
import sys, os, time, itertools, warnings, json
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import QuantileTransformer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from floptics import FLOPTICS
from delays import draw_delay
from adaptive_floptics import AdaptiveFLOPTICS
from diag_v31 import label_diag
from gate_v2 import all_gates, sar_relabel, sar_weight
SAR = os.environ.get("MULE_SAR", "")
from scipy.stats import rankdata

VAR = sys.argv[1] if len(sys.argv) > 1 else "bal"
NSEED = int(sys.argv[2]) if len(sys.argv) > 2 else 5
TUNED = len(sys.argv) > 3 and sys.argv[3] == "tuned"
TP = json.load(open(os.environ.get("MULE_TP") or "./results/tuned_params_paysim.json")) if TUNED else {}
SUF = os.environ.get("MULE_OUT", "")
DENS = os.environ.get("MULE_DENSITY", "1") == "1"
BUDGETS = (0.001, 0.005, 0.01, 0.05)


def hp(method, c):
    return TP.get(method, {}).get(str(c)) if TUNED else None
D = "./data/paysim"
R = os.environ.get("MULE_R", "./results")
sfx = "_nobal" if VAR == "nobal" else ""
tr = pd.read_parquet(f"{D}/feat_train{sfx}.parquet")
te = pd.read_parquet(f"{D}/feat_test{sfx}.parquet")
FEATS = [c for c in tr.columns if c not in ("acct", "y_window", "first_fraud_t")]
Xtr, Xte = tr[FEATS].values.astype(np.float32), te[FEATS].values.astype(np.float32)
ytr, yte = tr.y_window.values, te.y_window.values
T_END = 248
P = dict(objective="binary", learning_rate=0.1, num_leaves=63, min_child_samples=5, feature_fraction=0.8,
         bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4)
# MULE_DETERMINISTIC=1: bit-identical re-runs (LightGBM deterministic mode); default off = settings used for the paper
if os.environ.get("MULE_DETERMINISTIC") == "1":
    P.update(deterministic=True, force_col_wise=True)
K, NEG_SUB = 3, 100_000
fft = tr.first_fraud_t.values
ACT = (tr.in_cnt.fillna(0).values + tr.out_cnt.fillna(0).values).astype(float)   # for the feature-dependent delay
te_seen = te.acct.isin(tr.acct).values
FIXED = ~te.acct.isin(tr.acct[tr.y_window.values == 1]).values   # fixed candidate set: no fraud received in the training window


def fit_predict(X, y, Xp, seed, balanced=True, raw=False, hp=None):
    w = np.where(y == 1, (y == 0).sum() / max(1, y.sum()), 1.0) if balanced else None
    hp = dict(hp or {}); rounds = hp.pop("rounds", 200)
    return lgb.train({**P, **hp, "seed": seed}, lgb.Dataset(X, y, weight=w), rounds).predict(Xp, raw_score=raw)


if os.environ.get("MULE_LEARNER") == "lr":   # ROUND 3 (PLAN_round3_2026-12-12): bagging PU logistic regression
    from lr_learner import lr_fit_predict as fit_predict
    print("learner: logistic regression", flush=True)


def evaluate(score, excl_accts):
    keep = ~te.acct.isin(excl_accts).values
    y, s = yte[keep], score[keep]
    new = (~te_seen[keep]) | (y == 0)
    out = {}
    for name, yy, ss in (("all", y, s), ("new", y[new], s[new]), ("fixed", yte[FIXED], score[FIXED])):
        o = np.argsort(-ss); k1 = max(1, int(0.01 * len(yy))); kp = int(yy.sum())
        out[name] = dict(auprc=average_precision_score(yy, ss), auroc=roc_auc_score(yy, ss),
                         recall_at_1pct=yy[o[:k1]].sum() / kp, prec_at_k=yy[o[:kp]].mean(), n_pos=kp,
                         n_cand=len(yy), prevalence=kp / len(yy), n_excluded=len(yte) - len(yy))
        for b in BUDGETS:
            kb = max(1, int(round(b * len(yy)))); tp = int(yy[o[:kb]].sum())
            out[name].update({f"p_at_{b * 100:g}pct": tp / kb, f"r_at_{b * 100:g}pct": tp / max(1, kp), f"tp_at_{b * 100:g}pct": tp})
    return out


def rerank(score, mask, excl):
    keep = ~te.acct.isin(excl).values
    res, base = evaluate(np.where(mask, score - 10.0, score), excl), evaluate(score, excl)
    return res, dict(demoted_frac=float(mask[keep].mean()), demoted_mules=int(yte[keep][mask[keep]].sum()),
                     lost_tp_at_1pct=int(base["all"]["tp_at_1pct"] - res["all"]["tp_at_1pct"]))


def rankpct(x):
    return (np.argsort(np.argsort(x)) + 1) / len(x)


def bag(lab, NEG, rng, seed, h=None):
    global BAG_SD
    sc = np.zeros(len(Xte)); allp = []
    for k in range(K):
        nb = rng.choice(NEG, min(len(NEG), max(20 * len(lab), 20_000)), replace=False)
        ib = np.concatenate([lab, nb])
        pk = fit_predict(Xtr[ib], np.r_[np.ones(len(lab)), np.zeros(len(nb))], Xte, seed * 10 + k, balanced=False, hp=h)
        allp.append(rankpct(pk)); sc += pk / K
    BAG_SD = np.std(allp, axis=0)
    return sc


def bbe(kU, kL, nU, nL, delta=0.1):
    keys = np.unique(np.concatenate([kU, kL]))[::-1]
    qU = np.searchsorted(np.sort(-kU), -keys, side="right") / nU
    qL = np.searchsorted(np.sort(-kL), -keys, side="right") / nL
    cU, cL = np.sqrt(np.log(4 / delta) / (2 * nU)), np.sqrt(np.log(4 / delta) / (2 * nL))
    ub = (qU + cU) / np.maximum(qL - cL, 1e-12); ub[qL - cL <= 0] = np.inf
    ok = qL > 0
    j = int(np.argmin(ub)) if np.isfinite(ub).any() else int(np.flatnonzero(ok)[np.argmin(qU[ok] / qL[ok])])
    return min(1.0, qU[j] / max(qL[j], 1e-12))


# inverted FLOPTICS (label-free)
qt = QuantileTransformer(n_quantiles=200, random_state=0).fit(np.nan_to_num(Xtr, nan=-1))
pca = PCA(2, random_state=0).fit(qt.transform(np.nan_to_num(Xtr, nan=-1)))
Ztr = pca.transform(qt.transform(np.nan_to_num(Xtr, nan=-1)))
Zte = pca.transform(qt.transform(np.nan_to_num(Xte, nan=-1)))
# label-free MinPts rule: largest MinPts whose dense core still holds >= 20% of accounts
# (HI-Small's MinPts=5000 gives a 22% core)
for MP in (20000, 10000, 5000, 2000, 1000, 500, 200, 100, 50):
    fl = FLOPTICS(bin_size=100, min_pts=MP, eps=1.0, weighted=True).fit(Ztr)
    if (fl.labels_ >= 0).mean() >= 0.2:
        break
core = fl.labels_ >= 0
lab_te = fl.predict(Zte)
import time as _t; t_af = _t.time()
AF = AdaptiveFLOPTICS(resolutions=(25, 50, 100), n_shifts=2, eps=1.0, core_frac=float(core.mean()), seed=0).fit(Ztr)
D_tr, _, _ = AF.density(Ztr); D_te, _, _ = AF.density(Zte)
Q_CORE = 1 - float(core.mean())
D_tr = np.clip((D_tr - Q_CORE) / (1 - Q_CORE), 0, 1); D_te = np.clip((D_te - Q_CORE) / (1 - Q_CORE), 0, 1)
AF_TIME = _t.time() - t_af
C = np.arange(len(ytr))
filt = dict(min_pts=MP, n_clusters=int(fl.bin_label_.max() + 1), train_core_frac=float(core.mean()),
            train_posrate_core=float(ytr[core].mean()), train_posrate_noise=float(ytr[~core].mean()),
            train_posrate_all=float(ytr.mean()), train_pos_share_in_noise=float(ytr[~core].sum() / ytr.sum()),
            test_core_frac=float((lab_te >= 0).mean()), test_posrate_core=float(yte[lab_te >= 0].mean()),
            test_posrate_noise=float(yte[lab_te < 0].mean()), test_posrate_all=float(yte.mean()),
            test_pos_share_in_noise=float(yte[lab_te < 0].sum() / yte.sum()))
filt["min_pts"] = MP
OTHER = {}
if DENS:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from density_filters import fit_all
    Qtr, Qte = qt.transform(np.nan_to_num(Xtr, nan=-1)), qt.transform(np.nan_to_num(Xte, nan=-1))
    p10 = PCA(10, random_state=0).fit(Qtr)
    OTHER = fit_all(Ztr, Zte, p10.transform(Qtr), p10.transform(Qte), float(core.mean()))
    for nm, (trm, tem, sec) in OTHER.items():
        filt.update({f"{nm}_time_s": sec, f"{nm}_train_core_frac": float(trm.mean()),
                     f"{nm}_train_posrate_core": float(ytr[trm].mean()) if trm.any() else float("nan"),
                     f"{nm}_train_posrate_noise": float(ytr[~trm].mean()), f"{nm}_test_core_frac": float(tem.mean()),
                     f"{nm}_test_pos_share_in_core": float(yte[tem].sum() / yte.sum())})
if not TUNED or SUF:
    json.dump(filt, open(f"{R}/paysim_invfloptics_filter_{VAR}{SUF}.json", "w"), indent=1)
print("FLOPTICS filter:", {k: round(v, 5) if isinstance(v, float) else v for k, v in filt.items()}, flush=True)

LAMS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)


def ap_pu(y, s):
    o = np.argsort(-s); yy = y[o]; tp = np.cumsum(yy)
    return float((tp[yy == 1] / (np.flatnonzero(yy == 1) + 1)).mean())


def choose_lambda(z, s, info, seed):
    """Gate + lambda from the training window only: OOF naive score z on training candidates, PU labels s.
    lambda maximises PU-AP of rank(z) - lambda * D; the filter is switched on only if the paired bootstrap
    95% CI of the PU-AP gain over lambda = 0 lies above 0. No test labels are used."""
    rr = np.random.default_rng(20_000 + seed * 100 + int(100 * info["c"]) + 7 * info["delay_days"])
    idx = C if len(C) <= 150_000 else np.concatenate([C[s[C] == 1], rr.choice(C[s[C] == 0], 150_000, replace=False)])
    y = s[idx]; rz = rankpct(z[idx]); d = D_tr[np.searchsorted(C, idx)]
    if y.sum() < 2:
        return 0.0, dict(gate=0, gain_lo=float("nan"), lam_best=0.0)
    ap = {l: ap_pu(y, rz - l * d) for l in LAMS}
    lb = max(ap, key=ap.get)
    if lb == 0.0:
        return 0.0, dict(gate=0, gain_lo=0.0, lam_best=0.0)
    P_, U_ = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    gains = []
    for b in range(100):
        ib = np.concatenate([rr.choice(P_, len(P_)), rr.choice(U_, min(len(U_), 30_000))])
        gains.append(ap_pu(y[ib], rz[ib] - lb * d[ib]) - ap_pu(y[ib], rz[ib]))
    lo = float(np.quantile(gains, 0.025))
    return (lb if lo > 0 else 0.0), dict(gate=int(lo > 0), gain_lo=lo, lam_best=lb)


def soft(score, pen, excl):
    base = evaluate(score, excl)
    res = base if not np.any(pen) else evaluate(rankdata(score) / len(score) - pen, excl)
    return res, dict(lost_tp_at_1pct=int(base["all"]["tp_at_1pct"] - res["all"]["tp_at_1pct"]))




OUT = f"{R}/gatecmp_paysim{SUF}.csv"; OUTD = f"{R}/gatecmp_paysim_decisions{SUF}.csv"
rows, drows = [], []
B_BOOT = int(os.environ.get("MULE_BOOT", 2000))
filt["graded_cov_train"] = float((D_tr > 0).mean()); filt["graded_cov_test"] = float((D_te > 0).mean())
BLOCK = np.arange(len(ytr))


def soft_eval(score, pen, excl):
    return evaluate(score if not np.any(pen) else rankdata(score) / len(score) - pen, excl)


def bag_oof(s, fold, rng, seed, h):
    zb = np.zeros(len(s))
    for k in range(2):
        trn = np.flatnonzero(fold != k); L = trn[s[trn] == 1]; Uk = trn[s[trn] == 0]; tst = np.flatnonzero(fold == k)
        for b in range(K):
            nb = rng.choice(Uk, min(len(Uk), max(20 * len(L), 20_000)), replace=False)
            ib = np.concatenate([L, nb])
            zb[tst] += rankpct(fit_predict(Xtr[ib], np.r_[np.ones(len(L)), np.zeros(len(nb))], Xtr[tst],
                                           seed * 10 + 5 + k * K + b, balanced=False, hp=h)) / K
    return zb


pos0 = np.flatnonzero(ytr == 1)   # (added 2026-12-09 after the freeze: the first run crashed because this line was cut with the v1 logging block)
DONE = set()
if "resume" in sys.argv and os.path.exists(OUTD):
    old = pd.read_csv(OUTD); DONE = set(map(tuple, old[["delay_days", "c", "seed"]].drop_duplicates().values))
    drows = old.to_dict("records")
    rows = [r for r in pd.read_csv(OUT).to_dict("records") if (r["delay_days"], r["c"], r["seed"]) in DONE]
    print("resume:", len(DONE), "scenarios done", flush=True)
DELAYS = [int(x) for x in os.environ.get("MULE_DELAYS", "0,1,2").split(",")]
CS = [float(x) for x in os.environ.get("MULE_CS", "1.0,0.1,0.05,0.01").split(",")]
for delay, c, seed in itertools.product(DELAYS, CS, range(NSEED)):
    if (delay, c, seed) in DONE:
        continue
    t1 = _t.time()
    rng = np.random.default_rng(1000 * seed + int(100 * c) + 7 * delay)
    dl = draw_delay(rng, delay * 24, len(pos0), activity=ACT[pos0])
    disc = pos0[fft[pos0] + dl <= T_END]
    lab = disc[rng.random(len(disc)) < c] if c < 1 else disc
    if len(lab) < 5:
        lab = rng.choice(disc, 5, replace=False)
    if SAR:
        lab = sar_relabel(disc, c, sar_weight(SAR, ACT[disc], D_tr[disc]), np.random.default_rng(555 + 1000 * seed + int(100 * c) + 7 * delay))
    s = np.zeros(len(ytr), int); s[lab] = 1
    U = np.flatnonzero(s == 0); nU = len(U)
    excl = tr.acct.values[lab]
    fold = rng.integers(0, 2, len(s)); z = np.zeros(len(s))
    for k in range(2):
        trn = np.flatnonzero(fold != k); L = trn[s[trn] == 1]; Uk = trn[s[trn] == 0]
        Uk = Uk if len(Uk) <= NEG_SUB else rng.choice(Uk, NEG_SUB, replace=False)
        i = np.concatenate([L, Uk]); tst = np.flatnonzero(fold == k)
        z[tst] = fit_predict(Xtr[i], s[i], Xtr[tst], seed * 10 + k, raw=True)
    Us = U if nU <= NEG_SUB else rng.choice(U, NEG_SUB, replace=False)
    i = np.concatenate([lab, Us])
    sc_nv = fit_predict(Xtr[i], s[i], Xte, seed, hp=hp("Naive", c))
    sc_bag = bag(lab, U, rng, seed, hp("BaggingPU", c))
    zb = bag_oof(s, fold, np.random.default_rng(777 + 1000 * seed + int(100 * c) + 7 * delay), seed, hp("BaggingPU", c))
    info = dict(delay_days=delay, c=c, seed=seed, n_labelled=len(lab), discovered_frac=len(disc) / len(pos0))
    drows.append(dict(info, source="-", gate="_diag", **label_diag(s[C], D_tr)))   # v3.1
    for nm, sc in (("BaggingPU", sc_bag), ("Naive", sc_nv)):
        for l in LAMS:
            rows.append(dict(info, learner=nm, lam=l, **soft_eval(sc, l * D_te, excl)["all"]))
    rr = np.random.default_rng(20_000 + seed * 100 + int(100 * c) + 7 * delay)
    idx = C if len(C) <= 150_000 else np.concatenate([C[s[C] == 1], rr.choice(C[s[C] == 0], 150_000, replace=False)])
    d = D_tr[np.searchsorted(C, idx)]
    for src, zz in (("naive", z), ("bag", zb)):
        t2 = _t.time()
        dec, curve = all_gates(zz[idx], s[idx], d, BLOCK[idx], 30_000 + 1000 * seed + int(100 * c) + 7 * delay, B=B_BOOT)
        for gname, (lam, g) in dec.items():
            drows.append(dict(info, source=src, gate=gname, lam=lam, open=int(lam > 0), **g, gate_s=_t.time() - t2))
        drows.append(dict(info, source=src, gate="_pu_curve", **{f"pu_gain_{l}": v for l, v in curve.items()}))
    pd.DataFrame(rows).to_csv(OUT, index=False); pd.DataFrame(drows).to_csv(OUTD, index=False)
    print(f"d={delay} c={c} s={seed} total {_t.time() - t1:.0f}s", flush=True)
json.dump(filt, open(f"{R}/gatecmp_paysim_filter{SUF}.json", "w"), indent=1)
