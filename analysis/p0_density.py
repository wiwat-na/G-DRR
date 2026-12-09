import pandas as pd, numpy as np
F = {"HI-Small": ("hi_main_grid_v2.csv", "p2_grid_HI_v2.csv"),
     "LI-Small": ("li_main_grid_v2.csv", "p2_grid_LI_v2.csv"),
     "PaySim": ("paysim_grid_v2.csv", "p2_grid_PaySim_v2.csv")}
k = ["delay_days", "c", "seed"]; rows = []
for ds, (p0, p2) in F.items():
    a = pd.read_csv("results/p0_baselines/" + p0); a = a[a["eval"] == "all"]
    b = pd.read_csv("results/" + p2); b = b[b["eval"] == "all"]
    for src, d, models in (("P0", a, ["BaggingPU+kNN2-filter", "BaggingPU+kNN10-filter", "BaggingPU+DBSCAN-filter", "BaggingPU+OPTICS-filter", "BaggingPU+Random-demotion", "BaggingPU+InvFL-filter"]),
                           ("P2", b, ["BaggingPU+AFL-gated", "BaggingPU+InvFL-filter"])):
        base = d[d.model == "BaggingPU"].set_index(k).auprc
        for m in models:
            x = (d[d.model == m].set_index(k).auprc - base).dropna()
            for c, g in x.groupby(level="c"):
                rows.append(dict(ds=ds, src=src, model=m, c=c, d=g.mean(), W=(g > 1e-9).sum(), L=(g < -1e-9).sum()))
            rows.append(dict(ds=ds, src=src, model=m, c="all", d=x.mean(), W=(x > 1e-9).sum(), L=(x < -1e-9).sum()))
R = pd.DataFrame(rows); R.to_csv("results/density_baselines_vs_gated.csv", index=False)
R["s"] = R.d.map(lambda v: f"{v:+.4f}") + " " + R.W.astype(str) + "/" + R.L.astype(str)
for ds in F:
    print(ds); print(R[R.ds == ds].pivot(index=["src", "model"], columns="c", values="s").to_string())
