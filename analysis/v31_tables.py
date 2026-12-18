"""Descriptive tables for the ESWA revision (written 2026-12-11, after the confirmatory run; NOT part of the frozen protocol).
Per graph and policy: unrounded mean and CVaR10 of Delta with seed-bundle bootstrap 95% CIs, paired difference vs
PU-AP argmax and vs never, help / harm / false-open counts and change in true positives in the top-K% of the queue.
usage: python analysis/v31_tables.py <results_v3_dir> <condition_model.json> <out_csv>"""
import sys, json, numpy as np, pandas as pd

R, MODEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
K = ["c", "seed"]; BUD = ["0.1", "0.5", "1", "5"]; NB = 2000; rng = np.random.default_rng(20261211)
DS = {"HI-Medium": "him", "LI-Medium": "lim"}
M = json.load(open(MODEL))


def cvar(x, q=0.1):
    x = np.sort(np.asarray(x, float)); return x[:max(1, int(np.ceil(q * len(x))))].mean()


def policies(tag):
    cur = pd.read_csv(f"{R}/gatecmp_v31_{tag}.csv"); dec = pd.read_csv(f"{R}/gatecmp_decisions_v31_{tag}.csv")
    cur = cur[cur.delay_days == 0]; dec = dec[dec.delay_days == 0]
    bag = cur[cur.learner == "BaggingPU"].copy(); base = bag[bag.lam == 0].set_index(K)

    def delta(x):
        ix = list(map(tuple, x[K].values)); x = x.copy()
        x["delta"] = x.auprc.values - base.loc[ix, "auprc"].values
        for b in BUD:
            x[f"dtp_{b}"] = x[f"tp_at_{b}pct"].values - base.loc[ix, f"tp_at_{b}pct"].values
        return x
    bag = delta(bag); cols = K + ["lam", "delta"] + [f"dtp_{b}" for b in BUD]
    P = {"Never": bag[bag.lam == 0][cols].assign(open=0), "Always (graded, lambda=0.3)": bag[bag.lam == 0.3][cols].assign(open=1)}
    hard = delta(cur[cur.learner == "BaggingPU+InvFL-hard"]); hard["lam"] = np.nan
    P["Always (InvFL-hard)"] = hard[cols].assign(open=1)
    kn = delta(cur[cur.learner == "BaggingPU+kNN10-hard"]); kn["lam"] = np.nan
    P["Always (kNN10-hard)"] = kn[cols].assign(open=1)
    names = {"bag/argmax": "PU-AP argmax", "bag/iid": "Gate (bag/iid, primary)", "bag/split": "Gate (bag/split)",
             "bag/simul": "Gate (bag/simul)", "naive/v1": "Gate v1 (naive)"}
    for rule, nm in names.items():
        s, g = rule.split("/"); d = dec[(dec.source == s) & (dec.gate == g)][K + ["lam", "open"]]
        P[nm] = d.merge(bag[cols], on=K + ["lam"], how="left")
    tr = pd.read_csv(f"{R}/v31_test_runs.csv"); diag = tr[(tr.ds == tag) & (tr.delay_days == 0)][K + M["features"] + ["n_lab"]].copy()
    z = (diag[M["features"]].values - np.array(M["mean"])) / np.array(M["sd"])
    diag["lr_open"] = (1 / (1 + np.exp(-(z @ np.array(M["coef"]) + M["intercept"]))) > 0.5).astype(int)
    diag["R_open"] = ((diag.lp_core_enrich <= 1) & (diag.n_lab < 50)).astype(int)
    diag["Rc_open"] = ((diag.lp_core_enrich <= 1) & (diag.c <= 0.01)).astype(int)
    g3 = bag[bag.lam == 0.3][cols].drop(columns="lam")
    for nm, col in [("Rule R (primary, n_lab<50)", "R_open"), ("Rule Rc (reference, needs c)", "Rc_open"), ("Rule LR (deployable)", "lr_open")]:
        x = diag[K + [col]].rename(columns={col: "open"}).merge(g3, on=K)
        for v in ["delta"] + [f"dtp_{b}" for b in BUD]:
            x[v] = np.where(x.open == 1, x[v], 0.0)
        P[nm] = x
    return {k: v.sort_values(K).reset_index(drop=True) for k, v in P.items()}


def boot(x, ref, f):
    seeds = np.sort(x.seed.unique()); est = f(x.delta.values) - (f(ref.delta.values) if ref is not None else 0); bs = []
    gx = {s: x[x.seed == s].delta.values for s in seeds}; gr = {s: ref[ref.seed == s].delta.values for s in seeds} if ref is not None else None
    for _ in range(NB):
        pick = rng.choice(seeds, len(seeds))
        a = np.concatenate([gx[s] for s in pick]); b = f(np.concatenate([gr[s] for s in pick])) if gr else 0
        bs.append(f(a) - b)
    return est, np.quantile(bs, .025), np.quantile(bs, .975)


rows = []
for ds, tag in DS.items():
    P = policies(tag); ref = P["PU-AP argmax"]
    for nm, x in P.items():
        assert len(x) == 36, (ds, nm, len(x))
        m = boot(x, None, np.mean); cv = boot(x, None, cvar)
        dm = boot(x, ref, np.mean); dc = boot(x, ref, cvar)
        r = dict(graph=ds, policy=nm, n=len(x), mean=m[0], mean_lo=m[1], mean_hi=m[2], cvar10=cv[0], cvar_lo=cv[1], cvar_hi=cv[2],
                 d_mean_vs_argmax=dm[0], d_mean_lo=dm[1], d_mean_hi=dm[2], d_cvar_vs_argmax=dc[0], d_cvar_lo=dc[1], d_cvar_hi=dc[2],
                 worst_run=x.delta.min(), p_loss=(x.delta < -0.001).mean(), n_open=int(x.open.sum()),
                 n_help=int((x.delta > 0).sum()), n_harm=int((x.delta < 0).sum()), false_open=int(((x.open == 1) & (x.delta < 0)).sum()))
        for c, xc in x.groupby("c"):
            r[f"mean_c{c:g}"] = xc.delta.mean()
        for b in BUD:
            r[f"dtp_{b}"] = x[f"dtp_{b}"].mean()
        rows.append(r)
T = pd.DataFrame(rows); T.to_csv(OUT, index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(T[["graph", "policy", "mean", "mean_lo", "mean_hi", "cvar10", "cvar_lo", "cvar_hi", "d_cvar_vs_argmax", "d_cvar_lo", "worst_run", "n_open", "false_open", "n_help", "dtp_1"]].to_string(float_format=lambda v: f"{v:.5f}"))
