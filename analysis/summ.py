import sys, pandas as pd
d = pd.read_csv(sys.argv[1]); d = d[d["eval"] == "all"]
base = d[d.model == "BaggingPU"].set_index(["delay_days", "c", "seed"]).auprc
rows = []
for m, g in d.groupby("model"):
    g = g.set_index(["delay_days", "c", "seed"])
    if m.startswith("Naive"):
        b = d[d.model == "Naive"].set_index(["delay_days", "c", "seed"]).auprc
    else:
        b = base
    diff = (g.auprc - b.reindex(g.index)).dropna()
    for c, x in diff.groupby(level="c"):
        rows.append(dict(model=m, c=c, dAUPRC=x.mean(), W=(x > 1e-9).sum(), L=(x < -1e-9).sum(),
                         gate=g.loc[x.index].get("gate", pd.Series(dtype=float)).mean() if "gate" in g else float("nan"),
                         lost=g.loc[x.index].get("lost_tp_at_1pct", pd.Series(dtype=float)).mean() if "lost_tp_at_1pct" in g else float("nan")))
r = pd.DataFrame(rows)
print(r.pivot_table(index="model", columns="c", values="dAUPRC").round(4).to_string())
print(r.assign(WL=r.W.astype(str) + "/" + r.L.astype(str)).pivot(index="model", columns="c", values="WL").to_string())
print(r[r.model.str.contains("gated")].pivot_table(index="model", columns="c", values="gate").round(2).to_string())
