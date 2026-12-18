"""Descriptive per-scenario tables (dev and Medium) with unrounded values and seed-bootstrap CIs. Written 2026-12-11 after
the confirmatory run; not part of the frozen protocol.  usage: python analysis/v31_cond_tables.py <out_csv>"""
import sys, numpy as np, pandas as pd
rng = np.random.default_rng(7); NB = 2000
SRC = {"hi": ("HI-Small", "results_v31/gatecmp_v31_hi.csv", "results_v31/v31_dev_runs.csv"),
       "li": ("LI-Small", "results_v31/gatecmp_v31_li.csv", "results_v31/v31_dev_runs.csv"),
       "paysim": ("PaySim", "results_v31/gatecmp_paysim_v31.csv", "results_v31/v31_dev_runs.csv"),
       "elliptic": ("Elliptic", "results_v31/gatecmp_v31_elliptic.csv", "results_v31/v31_dev_runs.csv"),
       "him": ("HI-Medium", "results_v3/gatecmp_v31_him.csv", "results_v3/v31_test_runs.csv"),
       "lim": ("LI-Medium", "results_v3/gatecmp_v31_lim.csv", "results_v3/v31_test_runs.csv")}
K = ["c", "seed"]; rows = []
for tag, (name, cur_f, run_f) in SRC.items():
    cur = pd.read_csv(cur_f); cur = cur[(cur.delay_days == 0) & (cur.learner == "BaggingPU")]
    b0 = cur[cur.lam == 0].set_index(K); b3 = cur[cur.lam == 0.3].set_index(K)
    tp = (b3["tp_at_1pct"] - b0["tp_at_1pct"]).rename("dtp1").reset_index()
    r = pd.read_csv(run_f); r = r[(r.ds == tag) & (r.delay_days == 0)].merge(tp, on=K)
    for c, x in r.groupby("c"):
        d = x.delta_g.values; bs = [rng.choice(d, len(d)).mean() for _ in range(NB)]
        rows.append(dict(dataset=name, c=c, n=len(x), median_n_lab=x.n_lab.median(), enrichment=x.lp_core_enrich.median(),
                         help=int((d > 0).sum()), mean_delta=d.mean(), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975),
                         pu_gain=x["pu_gain_0.3"].mean(), pu_gain_sd=x["pu_gain_0.3"].std(), dtp1=x.dtp1.mean()))
T = pd.DataFrame(rows); T.to_csv(sys.argv[1], index=False)
pd.set_option("display.width", 220); print(T.to_string(float_format=lambda v: f"{v:.6f}"))
