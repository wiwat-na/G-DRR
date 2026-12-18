"""Round 3, S1 (PLAN_round3_2026-12-12.md): feature-dependent labelling on HI-Small and LI-Small, LightGBM, d = 0,
c in {10, 5, 1}%, seeds 0-8. Compares SCAR (v3.1 dev runs), sparse-first and dense-first labelling.
Per graph x mechanism x policy: mean change in AUPRC, CVaR10, runs helped, gate open count, false opens (opened and lost),
change in TP in the top 1%; plus the median core enrichment of the labelled positives. Descriptive; no test.
usage: python analysis/r3_sar.py <results_v31_dir> <results_r3_dir> <out_prefix>"""
import sys, numpy as np, pandas as pd

V31, R3, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
K = ["c", "seed"]; CS = [0.1, 0.05, 0.01]


def cvar(x, q=0.1):
    x = np.sort(np.asarray(x, float)); return x[:max(1, int(np.ceil(q * len(x))))].mean()


def load(tag, mech):
    if mech == "SCAR":
        cur = pd.read_csv(f"{V31}/gatecmp_v31_{tag}.csv"); dec = pd.read_csv(f"{V31}/gatecmp_decisions_v31_{tag}.csv")
    else:
        cur = pd.read_csv(f"{R3}/gatecmp_sar{mech}_{tag}.csv"); dec = pd.read_csv(f"{R3}/gatecmp_decisions_sar{mech}_{tag}.csv")
    cur = cur[(cur.delay_days == 0) & cur.c.isin(CS)]; dec = dec[(dec.delay_days == 0) & dec.c.isin(CS)]
    return cur, dec


rows = []
for g, tag in [("HI-Small", "hi"), ("LI-Small", "li")]:
    for mech in ["SCAR", "sparse", "dense"]:
        try:
            cur, dec = load(tag, mech)
        except FileNotFoundError:
            continue
        bag = cur[cur.learner == "BaggingPU"]
        base = bag[bag.lam == 0].set_index(K)
        diag = dec[dec.gate == "_diag"].set_index(K)

        def add(x):
            ix = list(map(tuple, x[K].values)); x = x.copy()
            x["delta"] = x.auprc.values - base.loc[ix, "auprc"].values
            x["dtp1"] = x.tp_at_1pct.values - base.loc[ix, "tp_at_1pct"].values
            return x
        b = add(bag)
        pol = {"Always (graded, lambda=0.3)": b[b.lam == 0.3].assign(open=1)}
        for s, gname, nm in [("bag", "argmax", "PU-AP argmax"), ("bag", "iid", "Gate (bag/iid)")]:
            d = dec[(dec.source == s) & (dec.gate == gname)][K + ["lam", "open"]]
            pol[nm] = d.merge(b[K + ["lam", "delta", "dtp1"]], on=K + ["lam"], how="left")
        for nm, x in pol.items():
            for c in CS + ["all"]:
                xc = x if c == "all" else x[x.c == c]
                if len(xc) == 0:
                    continue
                dc = diag if c == "all" else diag[diag.index.get_level_values("c") == c]
                rows.append(dict(graph=g, mech=mech, policy=nm, c=c, n=len(xc), base_ap=base.auprc.mean() if c == "all" else base.loc[c].auprc.mean(),
                                 enrich=dc.lp_core_enrich.median(), n_lab=dc.n_lab.median(), mean=xc.delta.mean(), cvar10=cvar(xc.delta),
                                 n_help=int((xc.delta > 0).sum()), n_open=int(xc.open.sum()),
                                 false_open=int(((xc.open == 1) & (xc.delta < 0)).sum()), dtp1=xc.dtp1.mean()))
T = pd.DataFrame(rows); T.to_csv(OUT + ".csv", index=False)
pd.set_option("display.width", 250)
print(T.to_string(float_format=lambda v: f"{v:.5f}"))
