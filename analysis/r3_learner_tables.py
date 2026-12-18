"""Round 3 (PLAN_round3_2026-12-12, L1): LightGBM vs logistic bagging PU, graded grid penalty lambda = 0.3, d = 0.
usage: python analysis/r3_learner_tables.py <out_prefix>"""
import sys, os, numpy as np, pandas as pd
O = sys.argv[1]; rng = np.random.default_rng(20261212)
G = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
R3S = R3M = os.environ.get("R3", f"{G}/results_r3")              # logistic-learner per-run outputs
SRC = {  # graph: (lgbm fraction file, lgbm fixed-count pattern or None, lr file)
    "HI-Small": (f"{G}/results_v31/gatecmp_v31_hi.csv", f"{G}/results_fx/gatecmp_fx{{n}}_hi.csv", f"{R3S}/gatecmp_lr_hi.csv"),
    "LI-Small": (f"{G}/results_v31/gatecmp_v31_li.csv", f"{G}/results_fx/gatecmp_fx{{n}}_li.csv", f"{R3S}/gatecmp_lr_li.csv"),
    "PaySim": (f"{G}/results_v31/gatecmp_paysim_v31.csv", None, f"{R3S}/gatecmp_paysim_lr.csv"),
    "Elliptic": (f"{G}/results_v31/gatecmp_v31_elliptic.csv", None, f"{R3S}/gatecmp_lr_elliptic.csv"),
    "HI-Medium": (f"{G}/results_v3/gatecmp_v31_him.csv", f"{G}/results_fx/gatecmp_fx{{n}}_him.csv", f"{R3M}/gatecmp_lr_him.csv"),
    "LI-Medium": (f"{G}/results_v3/gatecmp_v31_lim.csv", f"{G}/results_fx/gatecmp_fx{{n}}_lim.csv", f"{R3M}/gatecmp_lr_lim.csv"),
}
def ci(v, B=2000):
    b = rng.choice(v, (B, len(v))).mean(1); return np.quantile(b, [.025, .975])
def cells(x, setting_col):
    x = x[(x.delay_days == 0) & (x.learner == "BaggingPU")]
    out = {}
    for key, g in x.groupby(setting_col):
        b = g[g.lam == 0].set_index("seed").sort_index(); r = g[np.isclose(g.lam, 0.3)].set_index("seed").sort_index()
        if len(b) < 9 or len(r) < 9: continue
        out[key] = dict(base=b.auprc.values, d=(r.auprc - b.auprc).values, dtp=(r.tp_at_1pct - b.tp_at_1pct).values)
    return out
rows = []
for gname, (fl, fx, flr) in SRC.items():
    L = {}
    if os.path.exists(fl): L.update({f"c={k:g}": v for k, v in cells(pd.read_csv(fl), "c").items()})
    if fx:
        for n in (25, 50, 100):
            f = fx.format(n=n)
            if os.path.exists(f): L.update({f"n={n}": v for v in cells(pd.read_csv(f), "c").values()})
    R = {}
    if os.path.exists(flr):
        x = pd.read_csv(flr)
        if "n_target" not in x: x["n_target"] = 0
        for (nt, c), g in x.groupby(["n_target", "c"]):
            for k, v in cells(g, "c").items():
                R[f"n={nt}" if nt else f"c={k:g}"] = v
    for s in sorted(set(L) | set(R), key=lambda k: (k[0], float(k[2:]))):
        row = dict(graph=gname, setting=s)
        for nm, D in (("lgbm", L), ("lr", R)):
            if s in D:
                v = D[s]; lo, hi = ci(v["d"])
                row.update({f"{nm}_base": v["base"].mean(), f"{nm}_help": int((v["d"] > 0).sum()), f"{nm}_mean": v["d"].mean(),
                            f"{nm}_lo": lo, f"{nm}_hi": hi, f"{nm}_dtp1": v["dtp"].mean()})
        if s in L and s in R:
            row["same_sign_runs"] = int((np.sign(L[s]["d"]) == np.sign(R[s]["d"])).sum())
        rows.append(row)
T = pd.DataFrame(rows); T.to_csv(O + ".csv", index=False)
pd.set_option("display.width", 250); print(T.round(5).to_string(index=False))
