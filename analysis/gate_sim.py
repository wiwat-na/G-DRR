import pandas as pd, numpy as np, sys
LAMS = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
allr = []
for ds in ["li", "hi"]:
    d = pd.read_csv(f"results/dev/p2_grid_full_{ds}_gate.csv"); d = d[d["eval"] == "all"]
    k = ["delay_days", "c", "seed"]
    base = d[d.model == "BaggingPU"].set_index(k).auprc
    g = d[d.model == "BaggingPU+AFL-gated"].set_index(k)
    for l in LAMS:
        g[f"d_{l}"] = d[d.model == f"BaggingPU+AFL-lam{l}"].set_index(k).auprc - base
    g["ds"] = ds
    allr.append(g.reset_index())
G = pd.concat(allr)
G["gq2.5"] = G.gain_lo
def apply(rule):
    out = []
    for _, r in G.iterrows():
        lam = rule(r)
        out.append(0.0 if lam == 0 else r[f"d_{lam}"])
    return np.array(out)
def nearest(l):
    return min(LAMS, key=lambda x: abs(x - l))
rules = {
 "R0 current (q2.5)": lambda r: r.lam_best if r.gate == 1 else 0,
 "R1 q5": lambda r: r.lam_best if r.lam_best > 0 and r.get("gain_q5", -1) > 0 else 0,
 "R1 q10": lambda r: r.lam_best if r.lam_best > 0 and r.get("gain_q10", -1) > 0 else 0,
 "R1 q1": lambda r: r.lam_best if r.lam_best > 0 and r.get("gain_q1", -1) > 0 else 0,
 "R2 q2.5 + nL<=60": lambda r: r.lam_best if r.gate == 1 and r.nL_tr <= 60 else 0,
 "R2 q2.5 + nL<=100": lambda r: r.lam_best if r.gate == 1 and r.nL_tr <= 100 else 0,
 "R3 q2.5 half-lam": lambda r: nearest(r.lam_best / 2) if r.gate == 1 else 0,
 "R4 q2.5 lam<=0.3": lambda r: min(r.lam_best, 0.3) if r.gate == 1 else 0,
 "R5 q2.5 + relgain>=2%": lambda r: r.lam_best if r.gate == 1 and r[f"apgain_{r.lam_best}"] / r.ap0 >= 0.02 else 0,
 "R6 q2.5 + relgain>=5%": lambda r: r.lam_best if r.gate == 1 and r[f"apgain_{r.lam_best}"] / r.ap0 >= 0.05 else 0,
 "always lam0.3": lambda r: 0.3,
}
rows = []
for nm, f in rules.items():
    v = apply(f)
    for c in sorted(G.c.unique()):
        m = (G.c == c).values
        rows.append(dict(rule=nm, c=c, sum=v[m].mean(), W=(v[m] > 1e-9).sum(), L=(v[m] < -1e-9).sum()))
    rows.append(dict(rule=nm, c="all", sum=v.mean(), W=(v > 1e-9).sum(), L=(v < -1e-9).sum()))
R = pd.DataFrame(rows)
R["s"] = R["sum"].map(lambda x: f"{x*1e4:+.1f}") + " " + R.W.astype(str) + "/" + R.L.astype(str)
print(R.pivot(index="rule", columns="c", values="s").to_string())
print(G.groupby(["ds","c"]).nL_tr.mean().round(0).to_string())
