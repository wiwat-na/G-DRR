import pandas as pd, numpy as np
from scipy.stats import wilcoxon
F = {"HI-Small": "p2_grid_HI_v2.csv", "LI-Small": "p2_grid_LI_v2.csv", "PaySim": "p2_grid_PaySim_v2.csv"}
M = ["BaggingPU+AFL-gated", "BaggingPU+AFL-gated-unc", "BaggingPU+InvFL-filter", "BaggingPU+InvFL-soft0.1", "BaggingPU+InvFL-soft0.3", "BaggingPU+AFL-softD0.3"]
k = ["delay_days", "c", "seed"]
out, tests = [], []
for ds, f in F.items():
    d = pd.read_csv(f"results/{f}"); d = d[d["eval"] == "all"]
    b = d[d.model == "BaggingPU"].set_index(k)
    for m in M:
        g = d[d.model == m].set_index(k)
        diff = g.auprc - b.auprc
        for c in [0.01, 0.05, 0.1, 1.0, "all"]:
            x = diff if c == "all" else diff[diff.index.get_level_values("c") == c]
            lost = g.lost_tp_at_1pct.reindex(x.index)
            out.append(dict(ds=ds, model=m, c=c, base=b.auprc.reindex(x.index).mean(), d=x.mean(), W=(x > 1e-9).sum(), L=(x < -1e-9).sum(), lost=lost.mean()))
    # scenario-level paired test gated vs InvFL-hard, InvFL-soft0.1 (12 scenario means)
    sm = d[d.model.isin(M)].groupby(["model", "delay_days", "c"]).auprc.mean().unstack(0)
    for ref in ["BaggingPU+InvFL-filter", "BaggingPU+InvFL-soft0.1"]:
        dd = sm["BaggingPU+AFL-gated"] - sm[ref]
        p = wilcoxon(dd).pvalue
        tests.append(dict(ds=ds, ref=ref, mean=dd.mean(), W=(dd > 0).sum(), L=(dd < 0).sum(), p=p))
    print(ds, "AF fit s", round(d.af_time_s.dropna().mean(), 1))
O = pd.DataFrame(out)
O.to_csv("results/summary_v1.csv", index=False)
pd.set_option("display.width", 250)
for ds in F:
    t = O[O.ds == ds].copy(); t["cell"] = t.d.map(lambda v: f"{v:+.4f}") + " " + t.W.astype(str) + "/" + t.L.astype(str) + " (" + t.lost.round(1).astype(str) + ")"
    print(ds, "base AUPRC by c:", O[(O.ds == ds) & (O.model == M[0])].set_index("c").base.round(4).to_dict())
    print(t.pivot(index="model", columns="c", values="cell").to_string())
T = pd.DataFrame(tests)
p = T.p.values; o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
for i, j in enumerate(o):
    run = max(run, min(1, (m - i) * p[j])); adj[j] = run
T["p_holm"] = adj
print(T.round(4).to_string())
