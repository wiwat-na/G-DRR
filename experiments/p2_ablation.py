"""Step 8: main experiment grid for the paper (HI-Small), 2-hop SIGN graph features + LightGBM.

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
SCEN = list(itertools.product(DELAYS, CS, range(NSEED)))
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
t_af = time.time()
AF = AdaptiveFLOPTICS(resolutions=(25, 50, 100), n_shifts=2, eps=1.0, core_frac=float(core_c.mean()), seed=0).fit(Zc)
D_tr, Ud_tr, _ = AF.density(Zc)          # training candidates (label-free)
D_te, Ud_te, _ = AF.density(Zte)         # test accounts
Q_CORE = 1 - float(core_c.mean())       # graded penalty only inside the densest core_frac of training accounts
D_tr = np.clip((D_tr - Q_CORE) / (1 - Q_CORE), 0, 1)
D_te = np.clip((D_te - Q_CORE) / (1 - Q_CORE), 0, 1)
AF_TIME = time.time() - t_af
def _graded(D, cf):
    q = 1 - cf
    return np.clip((D - q) / (1 - q), 0, 1)
CF0 = float(core_c.mean())
VAR_D = {}            # name -> (D_train_candidates, D_test)
for nm, res, ns in (("res100", (100,), 1), ("res50", (50,), 2), ("res200", (200,), 2), ("res50-100-200", (50, 100, 200), 2)):
    af = AdaptiveFLOPTICS(resolutions=res, n_shifts=ns, eps=1.0, core_frac=CF0, seed=0).fit(Zc)
    a, _, _ = af.density(Zc); b, _, _ = af.density(Zte)
    VAR_D[nm] = (_graded(a, CF0), _graded(b, CF0))
a_raw, _, _ = AF.density(Zc); b_raw, _, _ = AF.density(Zte)
VAR_D["uniformD"] = (a_raw, b_raw)
for cf in (0.1, 0.3, 0.5):
    VAR_D[f"cf{cf}"] = (_graded(a_raw, cf), _graded(b_raw, cf))
VAR_D["P0core"] = (core_c.astype(float), (lab_te >= 0).astype(float))
for nm, (trm, tem, _) in OTHER.items():
    VAR_D[nm] = (trm.astype(float), tem.astype(float))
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


rows = []
OUT = f"{R}/p2_ablation_{VAR}{'_tuned' if TUNED else ''}{SUF}.csv"


def rerank(score, mask, excl):
    """Hard demotion of the accounts in mask below all others; also report how many test mules are demoted and
    how many true positives in the top 1% are lost relative to the unfiltered ranking."""
    keep = ~np.isin(te.acct_idx.values, excl)
    res = evaluate(np.where(mask, score - 10.0, score), excl)
    base = evaluate(score, excl)
    extra = dict(demoted_frac=float(mask[keep].mean()), demoted_mules=int(yte[keep][mask[keep]].sum()),
                 lost_tp_at_1pct=int(base["all"]["tp_at_1pct"] - res["all"]["tp_at_1pct"]))
    return res, extra


def rankpct(x):
    return (np.argsort(np.argsort(x)) + 1) / len(x)


LAMS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)


def ap_pu(y, s):
    o = np.argsort(-s); yy = y[o]; tp = np.cumsum(yy)
    return float((tp[yy == 1] / (np.flatnonzero(yy == 1) + 1)).mean())


def choose_lambda(z, s, info, seed, Dtr=None):
    """Gate + lambda from the training window only: OOF naive score z on training candidates, PU labels s.
    lambda maximises PU-AP of rank(z) - lambda * D; the filter is switched on only if the paired bootstrap
    95% CI of the PU-AP gain over lambda = 0 lies above 0. No test labels are used."""
    rr = np.random.default_rng(20_000 + seed * 100 + int(100 * info["c"]) + 7 * info["delay_days"])
    idx = C if len(C) <= 150_000 else np.concatenate([C[s[C] == 1], rr.choice(C[s[C] == 0], 150_000, replace=False)])
    y = s[idx]; rz = rankpct(z[idx]); d = (D_tr if Dtr is None else Dtr)[np.searchsorted(C, idx)]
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
    from scipy.stats import rankdata
    base = evaluate(score, excl)
    res = base if not np.any(pen) else evaluate(rankdata(score) / len(score) - pen, excl)
    return res, dict(lost_tp_at_1pct=int(base["all"]["tp_at_1pct"] - res["all"]["tp_at_1pct"]))


def rerankers(info, sc_bag, sc_nv, excl, seed, z, s):
    lam, g = choose_lambda(z, s, info, seed); g.update(af_time_s=AF_TIME)
    r, e = soft(sc_bag, lam * D_te, excl); e.update(g); log("AFL-gated", info, r, e)
    u = BAG_SD / max(BAG_SD.max(), 1e-12)
    r, e = soft(sc_bag, lam * (1 - u) * D_te, excl); e.update(g); log("AFL-gated-unc", info, r, e)
    for l in LAMS[1:]:
        log(f"AFL-fixed{l}", info, *soft(sc_bag, l * D_te, excl))
    for nm, (dtr, dte) in VAR_D.items():
        l2, g2 = choose_lambda(z, s, info, seed, Dtr=dtr)
        r, e = soft(sc_bag, l2 * dte, excl); e.update(g2); log(f"gated-{nm}", info, r, e)


def log(model, info, res, extra=None):
    for split, r in res.items():
        rows.append(dict(model=model, eval=split, variant=VAR, **info, **(extra or {}), **r))
    print(f"{model:22s} d={info['delay_days']} c={info['c']} s={info['seed']} nL={info['n_labelled']} "
          f"AUPRC={res['all']['auprc']:.4f} new={res['new']['auprc']:.4f} R@1%={res['all']['recall_at_1pct']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)


pos0, neg0 = C[ytr[C] == 1], C[ytr[C] == 0]
excl0 = tr.acct_idx.values[pos0]
DONE, ORACLE_DONE = set(), set()
if "resume" in sys.argv and os.path.exists(OUT):       # continue an interrupted run: keep finished scenarios
    old = pd.read_csv(OUT)
    k = ["delay_days", "c", "seed"]
    fin = old[old.model == "gated-OPTICS"][k].drop_duplicates()   # Random-RN is logged last in a scenario
    DONE = set(map(tuple, fin.values))
    ORACLE_DONE = set(old[old.model == "OracleBag"].seed)
    keep = old.model.eq("OracleBag") | old.set_index(k).index.isin(list(DONE))
    rows = old[keep].to_dict("records")
    print("resume:", len(DONE), "scenarios done", flush=True)
for seed in range(NSEED):
    if seed in ORACLE_DONE:
        continue
    rng = np.random.default_rng(seed)
    log("OracleBag", dict(delay_days=0, c=1.0, seed=seed, n_labelled=len(pos0)), evaluate(bag(pos0, neg0, rng, seed, hp("BaggingPU", 1.0)), excl0))

for delay, c, seed in SCEN:
    if (delay, c, seed) in DONE:
        continue
    t1 = time.time()
    s, lab, rng, disc = scenario(delay, c, seed)
    U = C[s[C] == 0]
    nL, nU = len(lab), len(U)
    excl = tr.acct_idx.values[lab]
    # priors from a 2-fold OOF naive score
    fold = rng.integers(0, 2, len(s)); z = np.zeros(len(s))
    for k in range(2):
        trn = C[fold[C] != k]; L = trn[s[trn] == 1]; Uk = sample(trn[s[trn] == 0], rng, NEG_SUB)
        i = np.concatenate([L, Uk]); tst = C[fold[C] == k]
        z[tst] = fit_predict(Str[i], s[i], Str[tst], seed * 10 + k, raw=True)
        wk = len(Uk) / max(1, len(L))
    p = 1 / (1 + np.exp(-z)); p_un = p / (p + (1 - p) * wk)
    N = len(C)
    info = dict(delay_days=delay, c=c, seed=seed, n_labelled=nL, discovered_frac=disc, pi_true=float(ytr[C].mean()),
                pi_EN=float(min(1.0, nL / (p_un[lab].mean() * N))),
                pi_BBE=float((nL + bbe(z[U], z[lab], nU, nL) * nU) / N))
    # Naive
    Us = sample(U, rng, NEG_SUB)
    i = np.concatenate([lab, Us])
    sc_nv = fit_predict(Str[i], s[i], Ste, seed, hp=hp("Naive", c))
    log("Naive", info, evaluate(sc_nv, excl))
    sc_bag = bag(lab, U, rng, seed, hp("BaggingPU", c))
    log("BaggingPU", info, evaluate(sc_bag, excl))
    log("BaggingPU+InvFL-filter", info, *rerank(sc_bag, lab_te >= 0, excl))
    rerankers(info, sc_bag, sc_nv, excl, seed, z, s)
    print(f"   scenario time {time.time() - t1:.0f}s  pi_EN={info['pi_EN']:.4f} pi_BBE={info['pi_BBE']:.4f} true={info['pi_true']:.4f}", flush=True)
print("done", time.time() - t0)
