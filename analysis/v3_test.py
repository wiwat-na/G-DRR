"""PROTOCOL_v3 analysis (confirmatory test on HI-Medium / LI-Medium). Written and hashed before the data were opened.
usage: python analysis/v3_test.py <results_dir> <out_dir>
Reads gatecmp_v3_{hi,li}.csv and gatecmp_decisions_v3_{hi,li}.csv written by experiments/p3_gate.py (MULE_OUT=_v3_hi / _v3_li)."""
import sys, os, json, numpy as np, pandas as pd

R, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True)
K = ["delay_days", "c", "seed"]; BUD = ["0.1", "0.5", "1", "5"]; NB = 2000
DS = {"HI-Medium": "_v3_hi", "LI-Medium": "_v3_li"}


def cvar(x, q=0.1):
    x = np.sort(np.asarray(x, float)); return x[:max(1, int(np.ceil(q * len(x))))].mean()


def load(suf):
    cur, dec = pd.read_csv(f"{R}/gatecmp{suf}.csv"), pd.read_csv(f"{R}/gatecmp_decisions{suf}.csv")
    bag = cur[cur.learner == "BaggingPU"].copy(); base = bag[bag.lam == 0].set_index(K)
    def delta(x):
        ix = list(map(tuple, x[K].values)); x = x.copy()
        x["delta"] = x.auprc.values - base.loc[ix, "auprc"].values
        for b in BUD:
            x[f"dtp_{b}"] = x[f"tp_at_{b}pct"].values - base.loc[ix, f"tp_at_{b}pct"].values
        return x
    bag = delta(bag); bag["best"] = bag.groupby(K).delta.transform("max")
    cols = K + ["lam", "delta", "best"] + [f"dtp_{b}" for b in BUD]
    d = dec[~dec.gate.isin(["_pu_curve"])].merge(bag[cols], on=K + ["lam"], how="left")
    d["rule"] = d.source + "/" + d.gate
    extra = [bag[bag.lam == 0][cols].assign(rule="never", open=0),
             bag[bag.lam == 0.3][cols].assign(rule="ungated-graded-0.3", open=1)]
    for nm in sorted(set(cur.learner) - {"BaggingPU", "Naive"}):
        x = delta(cur[cur.learner == nm]); x["best"] = np.nan; x["lam"] = np.nan
        extra.append(x[cols].assign(rule="ungated-" + nm.replace("BaggingPU+", ""), open=1))
    d = pd.concat([d] + extra, ignore_index=True)
    pc = dec[dec.gate == "_pu_curve"].drop(columns=["lam"], errors="ignore").merge(bag[K + ["lam", "delta"]], on=K)
    return d, pc


def summ(x):
    op = x[x.open == 1]
    r = dict(n=len(x), mean=x.delta.mean(), cvar10=cvar(x.delta), worst_run=x.delta.min(), q05=x.delta.quantile(.05),
             p_loss=(x.delta < -0.001).mean(), open=x.open.mean(), false_open_joint=((x.open == 1) & (x.delta < 0)).mean(),
             false_open_given_open=(op.delta < 0).mean() if len(op) else np.nan,
             false_close=((x.open == 0) & (x.best > 0.001)).mean() if x.best.notna().any() else np.nan,
             worst_c_mean=x.groupby("c").delta.mean().min())
    for c, xc in x.groupby("c"):
        r[f"mean_c{c:g}"] = xc.delta.mean()
    for dd, xd in x.groupby("delay_days"):
        r[f"mean_d{dd:g}"] = xd.delta.mean()
    for b in BUD:
        r[f"dtp_{b}"] = x[f"dtp_{b}"].mean()
    return r


def boot_cvar_diff(da, db, rng):
    """CVaR10(a) - CVaR10(b) pooled over datasets; resample seed bundles within dataset."""
    est = cvar(pd.concat(da).values) - cvar(pd.concat(db).values); bs = []
    for _ in range(NB):
        A, B = [], []
        for xa, xb in zip(da, db):
            seeds = xa.index.get_level_values("seed").unique()
            pick = rng.choice(seeds, len(seeds))
            A += [xa.xs(s, level="seed").values for s in pick]; B += [xb.xs(s, level="seed").values for s in pick]
        bs.append(cvar(np.concatenate(A)) - cvar(np.concatenate(B)))
    return est, float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95))


S, H, ALL = [], {}, {}
for ds, suf in DS.items():
    if not os.path.exists(f"{R}/gatecmp_decisions{suf}.csv"):
        continue
    d, pc = load(suf); ALL[ds] = d
    for rule, x in d.groupby("rule"):
        S.append(dict(ds=ds, rule=rule, **summ(x)))
    p = d[d.rule == "bag/iid"]
    H[ds] = dict(H2_cvar=cvar(p.delta), H2_ploss=(p.delta < -0.001).mean(),
                 H2_pass=bool(cvar(p.delta) >= -0.001 and (p.delta < -0.001).mean() <= 0.10),
                 H3_mean_c1=p[p.c == 0.01].delta.mean(), H3_pass=bool(p[p.c == 0.01].delta.mean() > 0),
                 H4_iid_worst_c=p.groupby("c").delta.mean().min(),
                 H4_invfl_worst_c=d[d.rule == "ungated-InvFL-hard"].groupby("c").delta.mean().min())
    H[ds]["H4_pass"] = bool(H[ds]["H4_iid_worst_c"] > H[ds]["H4_invfl_worst_c"])
    for src, x in pc.groupby("source"):
        for l in (0.1, 0.3, 1.0):
            y = x[x.lam == l]
            if len(y) > 2:
                H[ds][f"corr_{src}_{l}"] = float(np.corrcoef(y[f"pu_gain_{l}"], y.delta)[0, 1])
                H[ds][f"sign_{src}_{l}"] = float(((y[f"pu_gain_{l}"] > 0) == (y.delta > 0)).mean())
if ALL:
    rng = np.random.default_rng(0)
    da = [ALL[k][ALL[k].rule == "bag/iid"].set_index(K).delta.sort_index() for k in ALL]
    db = [ALL[k][ALL[k].rule == "bag/argmax"].set_index(K).delta.sort_index() for k in ALL]
    est, lo, hi = boot_cvar_diff(da, db, rng)
    H["pooled"] = dict(H1_cvar_diff=est, H1_lo90=lo, H1_hi90=hi, H1_pass=bool(lo > 0))
    pd.DataFrame(S).to_csv(f"{O}/v3_summary.csv", index=False)
    json.dump(H, open(f"{O}/v3_hypotheses.json", "w"), indent=1)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(pd.DataFrame(S)[["ds", "rule", "n", "mean", "cvar10", "worst_run", "p_loss", "open", "false_open_joint",
                           "worst_c_mean", "mean_c0.01", "dtp_1"]].round(4).to_string(index=False))
    print(json.dumps(H, indent=1))
