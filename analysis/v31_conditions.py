"""PROTOCOL_v3.1 condition analysis: can pre-deployment observables tell when density re-ranking helps or harms?

  python analysis/v31_conditions.py dev  <dev_dir>  <out_dir>   # LODO on the development data, then the frozen model
  python analysis/v31_conditions.py test <test_dir> <out_dir> <frozen_model.json>   # Medium, run once

Outcome per run: delta_g = AUPRC(bagging PU with the ungated graded penalty, lambda = 0.3) - AUPRC(bagging PU).
Observables (training-window PU labels and the label-free density only): log10 number of labelled positives,
labelled-positive core enrichment, and the bagging out-of-fold PU-AP gain at lambda = 0.3.
"""
import sys, json, glob, os
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

FEAT = ["log10_n_lab", "lp_core_enrich", "pu_gain_0.3"]
K = ["delay_days", "c", "seed"]; LAM = 0.3; NB = 2000


def load(runs, dec, name):
    a = pd.read_csv(runs); d = pd.read_csv(dec)
    b = a[a.learner == "BaggingPU"].copy(); b["lam"] = b.lam.round(3)
    base = b[b.lam == 0].set_index(K).auprc
    g = b[b.lam == LAM].set_index(K).auprc
    out = pd.DataFrame({"delta_g": g - base}).reset_index()
    dg = d[d.gate == "_diag"].set_index(K)[["n_lab", "log10_n_lab", "core_cov", "lp_core_share", "lp_core_enrich"]]
    pc = d[(d.source == "bag") & (d.gate == "_pu_curve")].set_index(K)[["pu_gain_0.3"]]
    gi = d[(d.source == "bag") & (d.gate == "iid")].set_index(K)[["lam"]].rename(columns={"lam": "lam_iid"})
    out = out.join(dg, on=K).join(pc, on=K).join(gi, on=K)
    gl = b.set_index(K + ["lam"]).auprc
    out["delta_iid"] = [gl.get((r.delay_days, r.c, r.seed, round(r.lam_iid, 3)), np.nan) - base[(r.delay_days, r.c, r.seed)]
                        for r in out.itertuples()]
    out["ds"] = name
    return out[out.delay_days == 0].reset_index(drop=True)


def find(dirn):
    """(runs, decisions, name) for every dataset file in a directory written by the v3.1 scripts."""
    res = []
    for f in sorted(glob.glob(f"{dirn}/gatecmp*_v31*.csv")):
        if "decisions" in os.path.basename(f):
            continue
        if f.endswith("_elliptic.csv"):
            dec = f.replace(".csv", "_decisions.csv")
        else:
            dec = f.replace("gatecmp", "gatecmp_decisions", 1) if "paysim" not in f else f.replace("gatecmp_paysim", "gatecmp_paysim_decisions")
        name = os.path.basename(f).replace(".csv", "").split("_v31")[-1].strip("_") or "paysim"
        if "paysim" in f:
            name = "paysim"
        res.append((f, dec, name))
    return res


def fit(df):
    mu = df[FEAT].mean(); sd = df[FEAT].std(ddof=0).replace(0, 1)
    m = LogisticRegression(C=1.0).fit(((df[FEAT] - mu) / sd).values, (df.delta_g > 0).astype(int).values)
    return dict(features=FEAT, mean=mu.tolist(), sd=sd.tolist(), coef=m.coef_[0].tolist(), intercept=float(m.intercept_[0]))


def predict(model, df):
    z = (df[model["features"]].values - np.array(model["mean"])) / np.array(model["sd"])
    return 1 / (1 + np.exp(-(z @ np.array(model["coef"]) + model["intercept"])))


def cvar(x, q=0.1):
    x = np.sort(np.asarray(x)); return float(x[:int(np.ceil(q * len(x)))].mean())


def score(df, p):
    y = (df.delta_g > 0).astype(int).values; act = p > 0.5
    r = dict(n=len(df), n_help=int(y.sum()), n_harm=int((1 - y).sum()),
             auroc=float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
             bal_acc=float(np.mean([(act[y == k] == k).mean() for k in (0, 1) if (y == k).any()])),
             mean_rule=float(np.where(act, df.delta_g, 0).mean()), cvar_rule=cvar(np.where(act, df.delta_g, 0)),
             mean_always=float(df.delta_g.mean()), cvar_always=cvar(df.delta_g),
             mean_iid=float(df.delta_iid.mean()), cvar_iid=cvar(df.delta_iid))
    return r


T_NLAB = 50          # fixed before Medium: smallest help/harm crossover in the development data (HI-Small)


def rule(df, kind="R"):
    """PRIMARY rule R: re-rank iff known positives are not over-represented in the dense core (enrichment <= 1) and
    fewer than T_NLAB positives are labelled. Rc (secondary): same with label fraction c <= 1% instead of the count."""
    ok = (df.lp_core_enrich <= 1).values
    return (ok & (df.n_lab < T_NLAB).values if kind == "R" else ok & (df.c <= 0.01).values).astype(float)


def _bundles(df):
    by_ds = {}
    for k in df[["ds", "seed"]].drop_duplicates().itertuples(index=False):
        by_ds.setdefault(k[0], []).append(np.flatnonzero((df.ds == k[0]).values & (df.seed == k[1]).values))
    return by_ds


def boot_balacc(df, act, seed=1):
    """one-sided 95% lower bound of balanced accuracy of a binary rule; seed bundles within dataset"""
    rng = np.random.default_rng(seed); y = (df.delta_g > 0).astype(int).values; act = np.asarray(act) > 0.5; vals = []
    by_ds = _bundles(df)
    for _ in range(NB):
        ix = np.concatenate([np.concatenate([v[j] for j in rng.integers(0, len(v), len(v))]) for v in by_ds.values()])
        yy, aa = y[ix], act[ix]
        if 0 < yy.sum() < len(ix):
            vals.append(np.mean([(aa[yy == k] == k).mean() for k in (0, 1)]))
    return float(np.quantile(vals, 0.05)) if vals else float("nan")


def boot_auc(df, p, seed=0):
    """one-sided 95% lower bound of AUROC; resampling unit = seed bundle within dataset"""
    rng = np.random.default_rng(seed); y = (df.delta_g > 0).astype(int).values; vals = []
    groups = {k: np.flatnonzero((df.ds == k[0]).values & (df.seed == k[1]).values) for k in df[["ds", "seed"]].drop_duplicates().itertuples(index=False)}
    by_ds = {}
    for k, ix in groups.items():
        by_ds.setdefault(k[0], []).append(ix)
    for _ in range(NB):
        ix = np.concatenate([np.concatenate([v[j] for j in rng.integers(0, len(v), len(v))]) for v in by_ds.values()])
        if 0 < y[ix].sum() < len(ix):
            vals.append(roc_auc_score(y[ix], p[ix]))
    return float(np.quantile(vals, 0.05)) if vals else float("nan")


if __name__ == "__main__":
    mode, src, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
    df = pd.concat([load(*t) for t in find(src)], ignore_index=True)
    df.to_csv(f"{out}/v31_{mode}_runs.csv", index=False)
    if mode == "dev":
        rows = []
        for k in sorted(df.ds.unique()):
            tr, te = df[df.ds != k], df[df.ds == k]
            rows.append(dict(heldout=k, **score(te, predict(fit(tr), te))))
        lodo = pd.DataFrame(rows); pooled = df.copy()
        pooled_p = np.concatenate([predict(fit(df[df.ds != k]), df[df.ds == k]) for k in sorted(df.ds.unique())])
        pooled = pd.concat([df[df.ds == k] for k in sorted(df.ds.unique())], ignore_index=True)
        lodo = pd.concat([lodo, pd.DataFrame([dict(heldout="pooled LODO", **score(pooled, pooled_p))])], ignore_index=True)
        for kind in ("R", "Rc"):
            for k in sorted(df.ds.unique()):
                te = df[df.ds == k]; rows.append(dict(heldout=f"{kind}:{k}", **score(te, rule(te, kind))))
            rows.append(dict(heldout=f"{kind}:pooled", **score(df, rule(df, kind))))
        lodo = pd.concat([lodo, pd.DataFrame(rows[len(lodo) - 1:])], ignore_index=True)
        lodo.to_csv(f"{out}/v31_dev_lodo.csv", index=False); print(lodo.round(4).to_string())
        model = fit(df); json.dump(model, open(f"{out}/v31_condition_model.json", "w"), indent=1); print(model)
    else:
        model = json.load(open(sys.argv[4])); p = predict(model, df)
        rR, rC = rule(df, "R"), rule(df, "Rc")
        res = dict(T_NLAB=T_NLAB, n_enrich_gt1=int((df.lp_core_enrich > 1).sum()),
                   R=dict(per_dataset={k: score(df[df.ds == k], rR[(df.ds == k).values]) for k in sorted(df.ds.unique())},
                          pooled=score(df, rR), balacc_lo95=boot_balacc(df, rR)),
                   Rc=dict(pooled=score(df, rC), balacc_lo95=boot_balacc(df, rC)),
                   LR=dict(per_dataset={k: score(df[df.ds == k], p[(df.ds == k).values]) for k in sorted(df.ds.unique())},
                           pooled=score(df, p), auroc_lo95=boot_auc(df, p)))
        y = (df.delta_g > 0).values
        res["H5_testable"] = bool(min(y.sum(), (~y).sum()) >= 3)
        res["H5_pass"] = bool(res["H5_testable"] and res["R"]["balacc_lo95"] > 0.5)
        hi_en = df.lp_core_enrich > 1
        res["H5a_enrich_gt1_mean_delta"] = float(df.delta_g[hi_en].mean()) if hi_en.any() else None
        json.dump(res, open(f"{out}/v31_test_conditions.json", "w"), indent=1); print(json.dumps(res, indent=1))
