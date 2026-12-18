"""Exploratory E1/E2 summary (PLAN_exploratory_2026-12-11.md). usage: python analysis/fx_summary.py <small_dir> <medium_dir> <out_prefix>"""
import sys, os, numpy as np, pandas as pd
S, M, O = sys.argv[1:4]; K = ["seed"]; rows = []; lam_rows = []
G = {"HI-Small": (S, "hi"), "LI-Small": (S, "li"), "HI-Medium": (M, "him"), "LI-Medium": (M, "lim")}
for n in (25, 50, 100):
    for g, (d, t) in G.items():
        f = f"{d}/gatecmp_fx{n}_{t}.csv"
        if not os.path.exists(f): continue
        x = pd.read_csv(f); x = x[x.delay_days == 0]
        base = x[(x.learner == "BaggingPU") & (x.lam == 0)].set_index(K)
        if len(base) < 9: continue
        for lr, nm in [("BaggingPU", "grid"), ("BaggingPU+kNN2-graded", "knn")]:
            for lam in sorted(x[x.learner == lr].lam.unique()):
                if lam == 0: continue
                y = x[(x.learner == lr) & (x.lam == lam)].set_index(K)
                dl = (y.auprc - base.auprc).values; dtp = (y.tp_at_1pct - base.tp_at_1pct).values
                lam_rows.append(dict(graph=g, n=n, penalty=nm, lam=lam, mean=dl.mean(), help=int((dl > 0).sum()), dtp1=dtp.mean(),
                                     sd=dl.std(ddof=1), base_ap=base.auprc.mean()))
L = pd.DataFrame(lam_rows); L.to_csv(O + "_bylam.csv", index=False)
E1 = L[(L.penalty == "grid") & (L.lam == 0.3)][["graph", "n", "help", "mean", "sd", "dtp1", "base_ap"]]
E1.to_csv(O + "_E1.csv", index=False)
E2 = L.pivot_table(index=["graph", "n", "lam"], columns="penalty", values=["mean", "help"]).reset_index()
E2.columns = ["_".join(c).strip("_") for c in E2.columns]; E2.to_csv(O + "_E2.csv", index=False)
pd.set_option("display.width", 200)
print(E1.to_string(index=False, float_format=lambda v: f"{v:.5f}")); print(E2.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
