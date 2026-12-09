import pandas as pd, numpy as np
F = {"HI-Small": "results/p2_ablation_HI.csv",
     "LI-Small": "results/p2_ablation_LI.csv",
     "PaySim": "results/p2_ablation_PaySim.csv"}
k = ["delay_days", "c", "seed"]; rows = []
for ds, f in F.items():
    d = pd.read_csv(f); d = d[d["eval"] == "all"]
    b = d[d.model == "BaggingPU"].set_index(k).auprc
    for m in d.model.unique():
        if m in ("BaggingPU", "Naive", "OracleBag"):
            continue
        x = (d[d.model == m].set_index(k).auprc - b).dropna()
        per_c = x.groupby(level="c").mean()
        lost = d[d.model == m].set_index(k).get("lost_tp_at_1pct")
        rows.append(dict(ds=ds, model=m, mean=x.mean(), worst_c=per_c.min(), c1=per_c.get(0.01), c100=per_c.get(1.0),
                         W=(x > 1e-9).sum(), L=(x < -1e-9).sum(),
                         gate_on=d[d.model == m].gate.mean() if "gate" in d and m.startswith(("gated", "AFL-gated")) else np.nan))
R = pd.DataFrame(rows)
R.to_csv("results/ablation_summary.csv", index=False)
pd.set_option("display.width", 250)
for ds in F:
    print(ds); print(R[R.ds == ds].drop(columns="ds").set_index("model").round(4).to_string())
