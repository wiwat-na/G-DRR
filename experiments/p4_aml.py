"""ROUND 3 (PLAN_round3_2026-12-12, exploratory): copy of p3_fixed.py with
  (a) MULE_LEARNER=lr: every fit uses lr_learner.lr_fit_predict (bagging PU logistic regression, item C03);
  (b) MULE_NLABS="0,25,50": several fixed counts in one process (0 = fraction mode, as p3_gate.py); n_target column;
  (c) MULE_SAR=dense: dense-first labelling w = D' + 0.05 (sparse-first stays gate_v2.sar_weight).
"""
"""EXPLORATORY (2026-12-11, after the v3.1 confirmatory analysis): copy of p3_gate.py with
  (a) MULE_NLAB=n: exactly n labelled positives drawn uniformly from the discovered positives (fixed count, item 17);
  (b) a matched graded kNN penalty (kNN2-graded: rank of minus the distance to the 50th neighbour in the same 2-D PCA
      embedding, same core fraction and clip rule as the shifted-grid penalty), evaluated at every lambda (item 04).
v3 runner (PROTOCOL_v3.md). Identical to p2_gate_compare.py except:
  (1) it also evaluates ungated HARD demotion of bagging PU for the inverted FLOPTICS core, the kNN2/kNN10/DBSCAN/OPTICS
      cores (density_filters.fit_all, same training coverage) and a random set of the same size (learner column
      "BaggingPU+<name>-hard"); used for the Medium holdout and to re-run the Table 6 baselines on Small;
  (2) MULE_NOGATE=1 skips the matched OOF fit and the gates (Table 6 re-run only; the naive OOF fit is kept so that
      every random draw, and hence every scenario, is identical to the v1/v2 runs).
"""
"""Revision: gate comparison (reviewer points 1, 3, 4, 8, 12, 17). Setup copied from p2_grid_dev.py.

Original header of the setup:
Step 8: main experiment grid for the paper (HI-Small), 2-hop SIGN graph features + LightGBM.

Candidates: accounts with >=1 counterparty in the train window (accounts with only self-transfers,
21% of accounts, contain no mule and are dropped from every method's negatives).

Methods (all P vs negatives, LightGBM; bagged ones average K=3 bags of P + max(20|P|, 20k) negatives):
  OracleBag   : true labels, no delay (upper bound; once per seed)
  Naive       : P vs all unlabelled candidates (class-balanced)
  BaggingPU   : Mordelet & Vert 2014
  Spy2step    : Liu et al. 2002 (balanced, fallback to lowest-50% if the spy threshold is empty)
  "Inverted" FLOPTICS: FLOPTICS (weighted, bin_size=100, MinPts=5000, eps'=1) on a LABEL-FREE 2-D PCA
  embedding of the SIGN features. Dense clusters = typical (normal) behaviour, noise = atypical.
  (A first try that used the dense core as reliable negatives scored AUPRC 0.03: the core is too easy.)
  InvFL-hard  : negatives = unlabelled candidates in FLOPTICS noise only (drop the easy dense core),
                i.e. density-based hard-negative selection. Bagged like BaggingPU.
  Random-RN   : control for InvFL-hard: random unlabelled subset of the SAME size
  BaggingPU+InvFL-filter : BaggingPU scores, test accounts in dense clusters demoted below all others
                (alert triage: analysts see atypical accounts first)
Priors reported per scenario (honest-negative reporting): Elkan-Noto and BBE on a 2-fold OOF naive score.
FLOPTICS filter evidence: positive rate in dense clusters vs noise, on train and on the test window
(test points assigned with FLOPTICS.predict on the train grid).

usage: python 08_main_grid.py [full|nofmt] [n_seeds] [tuned]
  nofmt = ablation that removes the 14 payment-format share features from every SIGN block.
"""
import os
import sys, time, itertools, warnings, json
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from floptics import FLOPTICS
import scipy.sparse as sps
from sklearn.decomposition import PCA

# P2: Adaptive FLOPTICS re-ranking on top of the P0 grid (same scenario draws as P0).
from adaptive_floptics import AdaptiveFLOPTICS
from diag_v31 import label_diag
from gate_v2 import all_gates, sar_relabel, sar_weight, LAMS
if os.environ.get("MULE_LEARNER") == "lr":
    from lr_learner import lr_fit_predict as fit_predict
    print("learner: logistic regression", flush=True)
SAR = os.environ.get("MULE_SAR", "")
VAR = sys.argv[1] if len(sys.argv) > 1 else "full"
NSEED = int(sys.argv[2]) if len(sys.argv) > 2 else 5
TUNED = len(sys.argv) > 3 and sys.argv[3] == "tuned"     # use per-method params chosen on the val window (14_tune.py)
TP = json.load(open(os.environ.get("MULE_TP") or f"{R}/tuned_params_{TAG or 'hi'}.json")) if TUNED else {}
if TUNED and "_windows" in TP:   # protocol check: hyper-parameters must be selected before the test window starts
    assert TP["_windows"]["tune_val_end_days"] * 1440 <= T_TRAIN_END, "tuning validation window overlaps the test window"
SUF = os.environ.get("MULE_OUT", "")
DENS = os.environ.get("MULE_DENSITY", "1") == "1"        # also fit the alternative density filters (E5)


def hp(method, c):
    return TP.get(method, {}).get(str(c)) if TUNED else None
DELAYS = [int(x) for x in os.environ.get("MULE_DELAYS", "0,1,2").split(",")]          # optional subset of the grid
CS = [float(x) for x in os.environ.get("MULE_CS", "1.0,0.1,0.05,0.01").split(",")]
SCEN = list(itertools.product(DELAYS, CS, range(NSEED)))   # expanded with NLABS below
K = 3
NEG_SUB = 100_000

Str = np.load(f"{D}/sign_train.npy")
Ste = np.load(f"{D}/sign_test.npy")
nf = len(FEATS)
if VAR == "nofmt":
    keep = [i for i, f in enumerate(FEATS) if "_fmt_" not in f]
    cols = np.concatenate([np.array(keep) + b * nf for b in range(Str.shape[1] // nf)])
    Str, Ste = Str[:, cols], Ste[:, cols]
print("features", Str.shape[1], flush=True)

A = sps.load_npz(f"{D}/adj_train.npz")
cand = np.asarray(A.sum(1)).ravel() > 0
C = np.flatnonzero(cand)
true_pi = ytr.mean()

# ---- inverted FLOPTICS (label-free, computed once)
t0 = time.time()
pca = PCA(2, random_state=0).fit(Str[C[::10]])
Zc = pca.transform(Str[C])
for MP in ((20000, 10000, 5000, 2000, 1000, 500) if (TAG or SUF) else (5000,)):   # label-free rule: largest MinPts with core >= 20%
    fl = FLOPTICS(bin_size=100, min_pts=MP, eps=1.0, weighted=True).fit(Zc)
    if (fl.labels_ >= 0).mean() >= 0.2:
        break
print("FLOPTICS MinPts", MP, flush=True)
core_c = fl.labels_ >= 0
core = np.zeros(len(ytr), bool); core[C] = core_c
Ate = sps.load_npz(f"{D}/adj_test.npz")
cand_te = np.asarray(Ate.sum(1)).ravel() > 0
Zte = pca.transform(Ste)
lab_te = fl.predict(Zte)
yte = te.y_window.values
filt = dict(fl_time_s=time.time() - t0, n_clusters=int(fl.bin_label_.max() + 1), eps=fl.eps_,
            train_core_frac=float(core_c.mean()), train_posrate_core=float(ytr[C][core_c].mean()),
            train_posrate_noise=float(ytr[C][~core_c].mean()), train_posrate_all=float(ytr[C].mean()),
            train_pos_share_in_noise=float(ytr[C][~core_c].sum() / ytr[C].sum()),
            test_core_frac=float((lab_te[cand_te] >= 0).mean()),
            test_posrate_core=float(yte[cand_te][lab_te[cand_te] >= 0].mean()),
            test_posrate_noise=float(yte[cand_te][lab_te[cand_te] < 0].mean()),
            test_posrate_all=float(yte[cand_te].mean()),
            test_pos_share_in_noise=float(yte[cand_te][lab_te[cand_te] < 0].sum() / yte[cand_te].sum()))
filt["min_pts"] = MP
# ---- alternative label-free density filters with the same training coverage (E5)
OTHER = {}
if DENS:
    from density_filters import fit_all
    pca10 = PCA(10, random_state=0).fit(Str[C[::10]])
    OTHER = fit_all(Zc, Zte, pca10.transform(Str[C]), pca10.transform(Ste), float(core_c.mean()))
    for nm, (trm, tem, sec) in OTHER.items():
        filt[f"{nm}_time_s"] = sec
        filt[f"{nm}_train_core_frac"] = float(trm.mean())
        filt[f"{nm}_train_posrate_core"] = float(ytr[C][trm].mean()) if trm.any() else float("nan")
        filt[f"{nm}_train_posrate_noise"] = float(ytr[C][~trm].mean())
        filt[f"{nm}_test_core_frac"] = float(tem[cand_te].mean())
        filt[f"{nm}_test_pos_share_in_core"] = float(yte[cand_te][tem[cand_te]].sum() / yte[cand_te].sum())
if not TUNED or SUF:
    json.dump(filt, open(f"{R}/invfloptics_filter_{VAR}{SUF}.json", "w"), indent=1)
np.save(f"{R}/invfloptics_reachability_{VAR}.npy", np.c_[fl.reachability_[fl.ordering_], fl.bin_label_[fl.ordering_]])
NOGATE = os.environ.get("MULE_NOGATE", "0") == "1"
HARD = {"InvFL": lab_te >= 0}
HARD.update({nm: np.asarray(tem, bool) for nm, (trm, tem, sec) in OTHER.items()})
t_af = time.time()
AF = AdaptiveFLOPTICS(resolutions=(25, 50, 100), n_shifts=2, eps=1.0, core_frac=float(core_c.mean()), seed=0).fit(Zc)
D_tr, Ud_tr, _ = AF.density(Zc)          # training candidates (label-free)
D_te, Ud_te, _ = AF.density(Zte)         # test accounts
Q_CORE = 1 - float(core_c.mean())       # graded penalty only inside the densest core_frac of training accounts
D_tr = np.clip((D_tr - Q_CORE) / (1 - Q_CORE), 0, 1)
D_te = np.clip((D_te - Q_CORE) / (1 - Q_CORE), 0, 1)
# (exploratory) matched graded kNN penalty
from sklearn.neighbors import NearestNeighbors as _NN
_rk = np.random.default_rng(0)
_ref = Zc[_rk.choice(len(Zc), min(100_000, len(Zc)), replace=False)]
_nn = _NN(n_neighbors=50).fit(_ref)
_dtr = -_nn.kneighbors(Zc)[0][:, -1]; _dte = -_nn.kneighbors(Zte)[0][:, -1]
_srt = np.sort(_dtr)
K_tr = np.searchsorted(_srt, _dtr, side="right") / len(_srt); K_te = np.searchsorted(_srt, _dte, side="right") / len(_srt)
K_tr = np.clip((K_tr - Q_CORE) / (1 - Q_CORE), 0, 1); K_te = np.clip((K_te - Q_CORE) / (1 - Q_CORE), 0, 1)
print("kNN-graded coverage train", round(float((K_tr > 0).mean()), 4), "test", round(float((K_te > 0).mean()), 4), flush=True)
NLABS = [int(x) for x in os.environ.get("MULE_NLABS", os.environ.get("MULE_NLAB", "0")).split(",")]
AF_TIME = time.time() - t_af
print("AdaptiveFLOPTICS fit+score", round(AF_TIME, 2), "s", flush=True)
print("FLOPTICS filter:", {k: round(v, 5) if isinstance(v, float) else v for k, v in filt.items()}, flush=True)


def rankpct(x):
    return (np.argsort(np.argsort(x)) + 1) / len(x)


def bag(lab, NEG, rng, seed, h=None):
    global BAG_SD
    sc = np.zeros(len(Ste)); allp = []
    for k in range(K):
        nb = rng.choice(NEG, min(len(NEG), max(20 * len(lab), 20_000)), replace=False)
        ib = np.concatenate([lab, nb])
        pk = fit_predict(Str[ib], np.r_[np.ones(len(lab)), np.zeros(len(nb))], Ste, seed * 10 + k, balanced=False, hp=h)
        allp.append(rankpct(pk)); sc += pk / K
    BAG_SD = np.std(allp, axis=0)
    return sc


def bbe(kU, kL, nU, nL, delta=0.1):
    keys = np.unique(np.concatenate([kU, kL]))[::-1]
    qU = np.searchsorted(np.sort(-kU), -keys, side="right") / nU
    qL = np.searchsorted(np.sort(-kL), -keys, side="right") / nL
    cU, cL = np.sqrt(np.log(4 / delta) / (2 * nU)), np.sqrt(np.log(4 / delta) / (2 * nL))
    ub = (qU + cU) / np.maximum(qL - cL, 1e-12)
    ub[qL - cL <= 0] = np.inf
    ok = qL > 0
    j = int(np.argmin(ub)) if np.isfinite(ub).any() else int(np.flatnonzero(ok)[np.argmin(qU[ok] / qL[ok])])
    return min(1.0, qU[j] / max(qL[j], 1e-12))



# ---- label-free blocks for the bootstrap: Louvain communities of the training graph (fixed seed)
import igraph
_A = (A + A.T).tocoo(); _m = _A.row < _A.col
_g = igraph.Graph(n=A.shape[0], edges=np.c_[_A.row[_m], _A.col[_m]].tolist()); _g.simplify()
import random; random.seed(0)
BLOCK = np.asarray(_g.community_multilevel().membership)
del _g, _A
filt["n_blocks_C"] = int(len(np.unique(BLOCK[C]))); filt["graded_cov_train"] = float((D_tr > 0).mean())
filt["graded_cov_test"] = float((D_te[cand_te] > 0).mean())
print("blocks", filt["n_blocks_C"], "graded coverage train", round(filt["graded_cov_train"], 4), flush=True)

OUT = f"{R}/gatecmp{SUF}.csv"; OUTD = f"{R}/gatecmp_decisions{SUF}.csv"
rows, drows = [], []
B_BOOT = int(os.environ.get("MULE_BOOT", 2000))


def soft_eval(score, pen, excl):
    from scipy.stats import rankdata
    return evaluate(score if not np.any(pen) else rankdata(score) / len(score) - pen, excl)


def bag_oof(lab_mask, fold, rng, seed, h):
    """Matched-learner OOF: 2-fold bagging PU over training candidates (same folds as the naive OOF)."""
    zb = np.zeros(len(lab_mask))
    for k in range(2):
        trn = C[fold[C] != k]; L = trn[lab_mask[trn] == 1]; Uk = trn[lab_mask[trn] == 0]; tst = C[fold[C] == k]
        for b in range(K):
            nb = rng.choice(Uk, min(len(Uk), max(20 * len(L), 20_000)), replace=False)
            ib = np.concatenate([L, nb])
            zb[tst] += rankpct(fit_predict(Str[ib], np.r_[np.ones(len(L)), np.zeros(len(nb))], Str[tst],
                                           seed * 10 + 5 + k * K + b, balanced=False, hp=h)) / K
    return zb


DONE = set()
if "resume" in sys.argv and os.path.exists(OUTD):
    old = pd.read_csv(OUTD); DONE = set(map(tuple, old[["delay_days", "c", "seed", "n_target"]].drop_duplicates().values))
    drows = old.to_dict("records"); rows = pd.read_csv(OUT).to_dict("records")
    rows = [r for r in rows if (r["delay_days"], r["c"], r["seed"], r["n_target"]) in DONE]
    print("resume:", len(DONE), "scenarios done", flush=True)
SCEN4 = [(d_, c_, s_, n_) for n_ in NLABS for (d_, c_, s_) in SCEN if n_ == 0 or c_ == 0.01]
for delay, c, seed, NLAB in SCEN4:
    if (delay, c, seed, NLAB) in DONE:
        continue
    t1 = time.time()
    s, lab, rng, disc = scenario(delay, c, seed)
    if NLAB:   # (exploratory) fixed count: exactly NLAB of the discovered positives
        _pos = np.flatnonzero(ytr == 1)
        _dl = draw_delay(np.random.default_rng(1000 * seed + int(100 * c) + 7 * delay), delay * DAY, len(_pos), activity=ACT[_pos])
        _disc = _pos[flt[tr.acct_idx.values[_pos]] + _dl <= T_TRAIN_END]
        lab = np.sort(np.random.default_rng(9000 + 100 * seed + NLAB).choice(_disc, min(NLAB, len(_disc)), replace=False))
        s = np.zeros(len(tr), int); s[lab] = 1
    if SAR:   # (fixed 2026-12-09 after the freeze: scenario() returns the discovered fraction, not the set; re-draw the same set)
        _r = np.random.default_rng(1000 * seed + int(100 * c) + 7 * delay); _pos = np.flatnonzero(ytr == 1)
        _dl = draw_delay(_r, delay * DAY, len(_pos), activity=ACT[_pos])
        dset = _pos[flt[tr.acct_idx.values[_pos]] + _dl <= T_TRAIN_END]
        lab = sar_relabel(dset, c, (np.bincount(C, D_tr, len(tr))[dset] + 0.05 if SAR == "dense" else sar_weight(SAR, ACT[dset], np.bincount(C, D_tr, len(tr))[dset])), np.random.default_rng(555 + 1000 * seed + int(100 * c) + 7 * delay))
        s = np.zeros(len(tr), int); s[lab] = 1
    U = C[s[C] == 0]
    excl = tr.acct_idx.values[lab]
    fold = rng.integers(0, 2, len(s)); z = np.zeros(len(s))          # identical to the v1 grid
    for k in range(2):
        trn = C[fold[C] != k]; L = trn[s[trn] == 1]; Uk = sample(trn[s[trn] == 0], rng, NEG_SUB)
        i = np.concatenate([L, Uk]); tst = C[fold[C] == k]
        z[tst] = fit_predict(Str[i], s[i], Str[tst], seed * 10 + k, raw=True)
    Us = sample(U, rng, NEG_SUB)
    i = np.concatenate([lab, Us])
    sc_nv = fit_predict(Str[i], s[i], Ste, seed, hp=hp("Naive", c))
    sc_bag = bag(lab, U, rng, seed, hp("BaggingPU", c))
    zb = None if NOGATE else bag_oof(s, fold, np.random.default_rng(777 + 1000 * seed + int(100 * c) + 7 * delay), seed, hp("BaggingPU", c))
    t_fit = time.time() - t1
    info = dict(delay_days=delay, c=c, seed=seed, n_labelled=len(lab), discovered_frac=disc, n_target=NLAB)
    for l in LAMS:
        if l > 0:
            rows.append(dict(info, learner="BaggingPU+kNN2-graded", lam=l, **soft_eval(sc_bag, l * K_te, excl)["all"]))
    drows.append(dict(info, source="-", gate="_diag", **label_diag(s[C], D_tr)))   # v3.1
    # test curve: every lambda, both learners (diagnostic; gates only pick a lambda from it)
    for nm, sc in (("BaggingPU", sc_bag), ("Naive", sc_nv)):
        for l in LAMS:
            r = soft_eval(sc, l * D_te, excl)["all"]
            rows.append(dict(info, learner=nm, lam=l, **r))
    # (v3) ungated hard demotion baselines
    _rb = rankpct(sc_bag)
    for nm, m in HARD.items():
        r = evaluate(_rb - 10.0 * m, excl)["all"]
        rows.append(dict(info, learner=f"BaggingPU+{nm}-hard", lam=float("nan"), **r))
    _rr = np.random.default_rng(4242 + 1000 * seed + int(100 * c) + 7 * delay)
    _m = np.zeros(len(Ste), bool); _m[_rr.choice(len(Ste), int(HARD["InvFL"].sum()), replace=False)] = True
    rows.append(dict(info, learner="BaggingPU+Random-hard", lam=float("nan"), **evaluate(_rb - 10.0 * _m, excl)["all"]))
    if NOGATE:
        pd.DataFrame(rows).to_csv(OUT, index=False); pd.DataFrame(drows + [dict(info, source="-", gate="nogate")]).to_csv(OUTD, index=False)
        drows.append(dict(info, source="-", gate="nogate"))
        print(f"d={delay} c={c} s={seed} total {time.time() - t1:.0f}s", flush=True)
        continue
    # gates: same subsample as v1 (all labelled + 150k unlabelled when larger)
    rr = np.random.default_rng(20_000 + seed * 100 + int(100 * c) + 7 * delay)
    idx = C if len(C) <= 150_000 else np.concatenate([C[s[C] == 1], rr.choice(C[s[C] == 0], 150_000, replace=False)])
    d = D_tr[np.searchsorted(C, idx)]
    for src, zz in (("naive", z), ("bag", zb)):
        t2 = time.time()
        dec, curve = all_gates(zz[idx], s[idx], d, BLOCK[idx], 30_000 + 1000 * seed + int(100 * c) + 7 * delay, B=B_BOOT)
        for gname, (lam, g) in dec.items():
            drows.append(dict(info, source=src, gate=gname, lam=lam, open=int(lam > 0),
                              **{k: v for k, v in g.items()}, gate_s=time.time() - t2))
        drows.append(dict(info, source=src, gate="_pu_curve", **{f"pu_gain_{l}": v for l, v in curve.items()}))
    pd.DataFrame(rows).to_csv(OUT, index=False); pd.DataFrame(drows).to_csv(OUTD, index=False)
    dd = {(r["source"], r["gate"]): r.get("lam") for r in drows if r["delay_days"] == delay and r["c"] == c and r["seed"] == seed}
    print(f"d={delay} c={c} s={seed} fit {t_fit:.0f}s total {time.time() - t1:.0f}s", dd, flush=True)
json.dump(filt, open(f"{R}/gatecmp_filter{SUF}.json", "w"), indent=1)
print("done", time.time() - t0)
