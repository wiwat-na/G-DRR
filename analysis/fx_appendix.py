"""Appendix E tables (exploratory E1/E2). usage: python analysis/fx_appendix.py <small_dir> <medium_dir> <cond_csv> <out_md>"""
import sys, os, numpy as np, pandas as pd
S, M, C, O = sys.argv[1:5]
G = {"HI-Small": (S, "hi"), "LI-Small": (S, "li"), "HI-Medium": (M, "him"), "LI-Medium": (M, "lim")}
rng = np.random.default_rng(20261211)
def ci(v, B=2000):
    b = rng.choice(v, (B, len(v))).mean(1); return np.quantile(b, [.025, .975])
cond = pd.read_csv(C); cond = cond[cond.c == 0.01].drop_duplicates("dataset").set_index("dataset")
e1, e2 = [], []
for g, (d, t) in G.items():
    for n in (25, 50, 100):
        f = f"{d}/gatecmp_fx{n}_{t}.csv"; fd = f"{d}/gatecmp_decisions_fx{n}_{t}.csv"
        if not os.path.exists(f): continue
        x = pd.read_csv(f); x = x[x.delay_days == 0]
        base = x[(x.learner == "BaggingPU") & (x.lam == 0)].set_index("seed").sort_index()
        if len(base) < 9: continue
        enr = np.nan
        if os.path.exists(fd):
            dd = pd.read_csv(fd); enr = dd[dd.gate == "_diag"].lp_core_enrich.median()
        def dl(lr, lam):
            y = x[(x.learner == lr) & (np.isclose(x.lam, lam))].set_index("seed").sort_index()
            return (y.auprc - base.auprc).values, (y.tp_at_1pct - base.tp_at_1pct).values
        v, tp = dl("BaggingPU", 0.3); lo, hi = ci(v)
        e1.append(dict(graph=g, n=n, enrich=enr, help=int((v > 0).sum()), mean=v.mean(), lo=lo, hi=hi, dtp1=tp.mean()))
        for lam in (0.1, 0.3, 1.0):
            a, _ = dl("BaggingPU", lam); b, _ = dl("BaggingPU+kNN2-graded", lam); dlo, dhi = ci(b - a)
            e2.append(dict(graph=g, n=n, lam=lam, grid=a.mean(), grid_help=int((a > 0).sum()), knn=b.mean(),
                           knn_help=int((b > 0).sum()), diff=(b - a).mean(), dlo=dlo, dhi=dhi))
E1, E2 = pd.DataFrame(e1), pd.DataFrame(e2)
E1.to_csv(O.replace(".md", "_E1.csv"), index=False); E2.to_csv(O.replace(".md", "_E2.csv"), index=False)
k = lambda v: f"{v*1e3:+.3f}"
L = ["Table E1. Fixed number of labelled positives (exploratory). Graded shifted-grid penalty, lambda = 0.3, no gate; 9 seeds per cell. "
     "Change in AUPRC (x 10^-3) with 95% seed-bootstrap CI. The last rows repeat the fixed-fraction result at c = 1% (Tables 1-2) for comparison.", "",
     "| Graph | Labelled positives | Enrichment (median) | Runs helped | Mean change [95% CI] | Change in TP, top 1% |", "|---|---|---|---|---|---|"]
for r in E1.itertuples():
    L.append(f"| {r.graph} | {r.n} | {r.enrich:.2f} | {r.help}/9 | {k(r.mean)} [{k(r.lo)}, {k(r.hi)}] | {r.dtp1:+.1f} |")
for g in G:
    if g in cond.index:
        r = cond.loc[g]
        L.append(f"| {g} | c = 1% (median {int(r.median_n_lab)}) | {r.enrichment:.2f} | {int(r.help)}/9 | {k(r.mean_delta)} [{k(r.lo)}, {k(r.hi)}] | {r.dtp1:+.1f} |")
L += ["", "Table E2. Matched graded penalties (exploratory): shifted-grid versus kNN (distance to the 50th neighbour), same PCA-2 embedding, "
      "core fraction, clip rule and lambda. Mean change in AUPRC (x 10^-3), runs helped of 9, and the paired difference kNN minus grid with 95% seed-bootstrap CI.", "",
      "| Graph | Labelled positives | lambda | Grid: mean (helped) | kNN: mean (helped) | kNN minus grid [95% CI] |", "|---|---|---|---|---|---|"]
for r in E2.itertuples():
    L.append(f"| {r.graph} | {r.n} | {r.lam:g} | {k(r.grid)} ({r.grid_help}/9) | {k(r.knn)} ({r.knn_help}/9) | {k(r.diff)} [{k(r.dlo)}, {k(r.dhi)}] |")
open(O, "w").write("\n".join(L) + "\n"); print("\n".join(L))
