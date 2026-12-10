"""Apply the pre-specified choice rule of PROTOCOL_v2.md to the tuning-split runs (HI-Small + LI-Small pooled)."""
import sys, json, numpy as np, pandas as pd
k = ["delay_days", "c", "seed"]; parts = []
for ds in ("hi", "li"):
    cur = pd.read_csv(f"results_dev/gatecmp_dev_{ds}.csv"); dec = pd.read_csv(f"results_dev/gatecmp_decisions_dev_{ds}.csv")
    cur = cur[cur.learner == "BaggingPU"]; b = cur[cur.lam == 0].set_index(k).auprc
    cur = cur.assign(delta=cur.auprc.values - b.loc[list(map(tuple, cur[k].values))].values)
    d = dec[dec.gate != "_pu_curve"].merge(cur[k + ["lam", "delta"]], on=k + ["lam"])
    parts.append(d.assign(ds=ds))
d = pd.concat(parts)
cvar = lambda x: np.sort(x)[:max(1, int(np.ceil(0.1 * len(x))))].mean()
S = d.groupby(["source", "gate"]).delta.agg(n="size", mean="mean", cvar10=cvar).reset_index()
print(S.round(5).to_string(index=False))
cand = S[S.gate.isin(["v1", "iid", "block", "simul", "split"])]
ok = cand[cand.cvar10 >= -0.001]
pool = ok if len(ok) else cand.assign(mean=cand.cvar10)
top = pool["mean"].max()
tied = pool[pool["mean"] >= top - 0.0002].copy()
rank = {"iid": 0, "block": 1, "split": 2, "simul": 3, "v1": 4}
tied["r"] = tied.gate.map(rank) * 2 + (tied.source != "naive")
ch = tied.sort_values("r").iloc[0]
out = dict(source=ch.source, gate=ch.gate, dev_mean=float(ch["mean"]), dev_cvar10=float(ch.cvar10),
           met_tolerance=bool(len(ok) > 0), tied=tied[["source", "gate", "mean", "cvar10"]].to_dict("records"))
print(json.dumps(out, indent=1)); json.dump(out, open(sys.argv[1], "w"), indent=1)
