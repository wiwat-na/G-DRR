"""Summarise gate-comparison runs: per (source, gate) run-level Delta AUPRC of re-ranked bagging PU vs bagging PU.
usage: python analysis/gatecmp_summary.py <curve.csv> <decisions.csv> [label] [out.csv]"""
import sys, numpy as np, pandas as pd
cur, dec = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
lab = sys.argv[3] if len(sys.argv) > 3 else ""
k = ["delay_days", "c", "seed"]
cur = cur[cur.learner == "BaggingPU"]
base = cur[cur.lam == 0].set_index(k)
cur = cur.assign(delta=cur.auprc.values - base.loc[list(map(tuple, cur[k].values)), "auprc"].values,
                 dtp1=cur.tp_at_1pct.values - base.loc[list(map(tuple, cur[k].values)), "tp_at_1pct"].values)
best = cur.groupby(k).delta.max().rename("best")
d = dec[dec.gate != "_pu_curve"].merge(cur[k + ["lam", "delta", "dtp1"]], on=k + ["lam"], how="left").join(best, on=k)
none = cur[cur.lam == 0][k].assign(source="-", gate="none", lam=0.0, open=0, delta=0.0, dtp1=0).join(best, on=k)
d = pd.concat([d, none], ignore_index=True)


def cvar(x, q=0.1):
    x = np.sort(x); n = max(1, int(np.ceil(q * len(x)))); return x[:n].mean()


rows = []
for (src, g), x in d.groupby(["source", "gate"]):
    r = dict(ds=lab, source=src, gate=g, n=len(x), mean=x.delta.mean(), cvar10=cvar(x.delta.values), min=x.delta.min(),
             p_loss=(x.delta < -0.001).mean(), open_rate=x.open.mean(),
             false_open=((x.open == 1) & (x.delta < 0)).mean(), false_close=((x.open == 0) & (x.best > 0.001)).mean(),
             dtp1_mean=x.dtp1.mean())
    for c, xc in x.groupby("c"):
        r[f"mean_c{c:g}"] = xc.delta.mean(); r[f"open_c{c:g}"] = xc.open.mean()
    rows.append(r)
S = pd.DataFrame(rows).sort_values(["source", "gate"])
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(S.round(4).to_string(index=False))
# correlation of training PU-AP gain with test Delta (per lambda > 0)
pc = dec[dec.gate == "_pu_curve"]
for src, x in pc.groupby("source"):
    rr = []
    for l in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
        m = x[k + [f"pu_gain_{l}"]].merge(cur[cur.lam == l][k + ["delta"]], on=k)
        rr.append(f"{l}:{np.corrcoef(m[f'pu_gain_{l}'], m.delta)[0, 1]:+.2f}")
    print("corr(PU-AP gain, test dAUPRC)", src, " ".join(rr))
if len(sys.argv) > 4:
    S.to_csv(sys.argv[4], index=False)
