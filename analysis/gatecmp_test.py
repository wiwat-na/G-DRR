"""Test-window analysis of the gate comparison (revision). Pre-specified endpoints: PROTOCOL_v2.md.
usage: python analysis/gatecmp_test.py <results_dir> <out_dir> [sar]
Reads gatecmp_{hi,li}.csv / gatecmp_decisions_{hi,li}.csv, gatecmp_paysim_v2.csv / gatecmp_paysim_decisions_v2.csv,
gatecmp_elliptic.csv / gatecmp_elliptic_decisions.csv (whichever exist)."""
import sys, os, json, numpy as np, pandas as pd

R, O = sys.argv[1], sys.argv[2]
os.makedirs(O, exist_ok=True)
FILES = {"HI-Small": ("gatecmp_hi.csv", "gatecmp_decisions_hi.csv"), "LI-Small": ("gatecmp_li.csv", "gatecmp_decisions_li.csv"),
         "PaySim": ("gatecmp_paysim_v2.csv", "gatecmp_paysim_decisions_v2.csv"),
         "Elliptic": ("gatecmp_elliptic.csv", "gatecmp_elliptic_decisions.csv")}
TAG = ""
if len(sys.argv) > 3 and sys.argv[3] == "sar":   # Section 5.9: feature-dependent (SAR) labelling runs
    TAG = "_sar"
    FILES = {f"{ds} SAR-{m}": (f.format(m=m), g.format(m=m)) for m in ("activity", "sparse") for ds, f, g in
             [("HI-Small", "gatecmp_sar_{m}_hi.csv", "gatecmp_decisions_sar_{m}_hi.csv"),
              ("PaySim", "gatecmp_paysim_sar_{m}.csv", "gatecmp_paysim_decisions_sar_{m}.csv")]}
K = ["delay_days", "c", "seed"]
BUD = ["0.1", "0.5", "1", "5"]
CH = json.load(open(os.path.join(os.path.dirname(__file__), "..", "experiments", "PROTOCOL_v2_choice.json")))
CHOSEN = (CH["source"], CH["gate"])


def cvar(x, q=0.1):
    x = np.sort(np.asarray(x)); return x[:max(1, int(np.ceil(q * len(x))))].mean()


def load(ds):
    fc, fd = (os.path.join(R, f) for f in FILES[ds])
    if not (os.path.exists(fc) and os.path.exists(fd)):
        return None
    cur, dec = pd.read_csv(fc), pd.read_csv(fd)
    cur = cur[cur.learner == "BaggingPU"].copy()
    base = cur[cur.lam == 0].set_index(K)
    ix = list(map(tuple, cur[K].values))
    cur["delta"] = cur.auprc.values - base.loc[ix, "auprc"].values
    for b in BUD:
        cur[f"dtp_{b}"] = cur[f"tp_at_{b}pct"].values - base.loc[ix, f"tp_at_{b}pct"].values
    cur["best"] = cur.groupby(K).delta.transform("max")
    cols = K + ["lam", "delta", "best", "auprc", "n_pos"] + [f"dtp_{b}" for b in BUD] + [f"tp_at_{b}pct" for b in BUD]
    d = dec[dec.gate != "_pu_curve"].merge(cur[[c for c in cols if c in cur]], on=K + ["lam"], how="left")
    none = cur[cur.lam == 0][[c for c in cols if c in cur]].assign(source="-", gate="none", open=0)
    d = pd.concat([d, none], ignore_index=True)
    done = set(map(tuple, dec[K].drop_duplicates().values))
    d = d[d.set_index(K).index.isin(list(done))]
    return d, dec[dec.gate == "_pu_curve"].drop(columns=["lam"]).merge(cur[K + ["lam", "delta"]], on=K)


def summary(d, ds):
    rows = []
    for (src, g), x in d.groupby(["source", "gate"]):
        op = x[x.open == 1]
        r = dict(ds=ds, source=src, gate=g, n=len(x), mean=x.delta.mean(), cvar10=cvar(x.delta), min=x.delta.min(),
                 q05=x.delta.quantile(0.05), p_loss=(x.delta < -0.001).mean(), open=x.open.mean(),
                 false_open=((x.open == 1) & (x.delta < 0)).mean(), loss_given_open=op.delta[op.delta < 0].mean() if len(op) else 0.0,
                 false_close=((x.open == 0) & (x.best > 0.001)).mean(),
                 mean_d0=x[x.delay_days == 0].delta.mean(), mean_dpos=x[x.delay_days > 0].delta.mean())
        for c, xc in x.groupby("c"):
            r[f"mean_c{c:g}"] = xc.delta.mean(); r[f"open_c{c:g}"] = xc.open.mean()
        for b in BUD:
            r[f"dtp_{b}"] = x[f"dtp_{b}"].mean()
        rows.append(r)
    return pd.DataFrame(rows)


def paired(d, a, b, nb=2000, seed=0):
    """Chosen rule a vs comparator b: difference in mean Delta and in CVaR10, bootstrap over seeds within scenario."""
    xa = d[(d.source == a[0]) & (d.gate == a[1])].set_index(K).delta
    xb = d[(d.source == b[0]) & (d.gate == b[1])].set_index(K).delta
    j = xa.index.intersection(xb.index); xa, xb = xa.loc[j], xb.loc[j]
    rng = np.random.default_rng(seed); df = pd.DataFrame(dict(a=xa, b=xb)).reset_index()
    groups = [g.index.values for _, g in df.groupby(["delay_days", "c"])]
    est = (xa.mean() - xb.mean(), cvar(xa) - cvar(xb))
    bs = []
    for _ in range(nb):
        ii = np.concatenate([rng.choice(g, len(g)) for g in groups])
        s = df.loc[ii]; bs.append((s.a.mean() - s.b.mean(), cvar(s.a) - cvar(s.b)))
    bs = np.array(bs)
    return dict(n=len(j), dmean=est[0], dmean_lo=np.quantile(bs[:, 0], .025), dmean_hi=np.quantile(bs[:, 0], .975),
                dcvar=est[1], dcvar_lo=np.quantile(bs[:, 1], .025), dcvar_hi=np.quantile(bs[:, 1], .975),
                wins=int((xa > xb + 1e-9).sum()), losses=int((xa < xb - 1e-9).sum()))


S, P, CORR = [], [], []
for ds in FILES:
    L = load(ds)
    if L is None:
        continue
    d, pc = L
    S.append(summary(d, ds))
    for b in [("bag", "argmax"), ("naive", "argmax"), ("naive", "v1"), ("-", "none"), ("bag", "simul"), ("bag", "block")]:
        if b != CHOSEN:
            P.append(dict(ds=ds, chosen="/".join(CHOSEN), vs="/".join(b), **paired(d, CHOSEN, b)))
    for src, x in pc.groupby("source"):
        for l in (0.1, 0.3, 1.0):
            col = f"pu_gain_{l}"; y = x[x.lam == l]
            if len(y) > 2:
                CORR.append(dict(ds=ds, source=src, lam=l, pearson=np.corrcoef(y[col], y.delta)[0, 1],
                                 sign_agree=float(((y[col] > 0) == (y.delta > 0)).mean())))
S, P, CORR = pd.concat(S), pd.DataFrame(P), pd.DataFrame(CORR)
S.to_csv(f"{O}/gatecmp_test{TAG}_summary.csv", index=False); P.to_csv(f"{O}/gatecmp_test{TAG}_paired.csv", index=False)
CORR.to_csv(f"{O}/gatecmp_test{TAG}_corr.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(S.reindex(columns=["ds", "source", "gate", "n", "mean", "cvar10", "min", "p_loss", "open", "false_open", "false_close",
         "mean_c0.01", "mean_c1", "mean_d0", "mean_dpos", "dtp_1"]).round(4).to_string(index=False))
print(P.round(4).to_string(index=False)); print(CORR.round(3).to_string(index=False))
