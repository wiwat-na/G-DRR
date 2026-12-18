"""Round 3 (audit M03): expected PU-AP under help, null and harm penalties, with and without score ties.
Fixed ranking: exact prediction a*dAP + (1-a)*dMRPR (no ties assumed) vs Monte Carlo over uniform label subsets.
Retrained: 2-fold OOF logistic model refitted on each label draw. Reports bias, SD and sign agreement."""
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap
from sklearn.linear_model import LogisticRegression
from scipy.stats import rankdata
R = np.random.default_rng(1)
SHIFT = {"help": -0.8, "null": 0.0, "harm": 0.8}       # mean density shift of positives

def terms(y, s):
    r = rankdata(-s, method="ordinal"); pos = np.flatnonzero(y == 1)
    return ap(y, s), float(np.mean(1.0 / r[pos]))

def make(n, pi, sep, shift, rng):
    y = (rng.random(n) < pi).astype(int)
    x = rng.normal(0, 1, (n, 5)); x[:, 0] += sep * y; x[:, 1] += 0.5 * sep * y
    dens = -np.abs(x[:, 2]) + shift * y + rng.normal(0, 0.5, n)
    q = np.quantile(dens, 0.8); D = np.clip((dens - q) / (dens.max() - q), 0, 1)
    return x, y, D

rows = []
for regime, shift in SHIFT.items():
    for ties in (False, True):
        for pi in (0.005, 0.02):
            for sep in (1.0, 2.0):
                x, y, D = make(20000, pi, sep, shift, R)
                s0 = x[:, 0] + 0.5 * x[:, 1]
                if ties: s0 = np.round(s0, 1)                     # about 60 distinct score values
                s1 = rankdata(s0) / len(s0) - 0.3 * D
                if ties: s1 = np.round(s1, 2)
                (A0, M0), (A1, M1) = terms(y, s0), terms(y, s1); N = y.sum()
                for c in (0.01, 0.05, 0.1, 0.3):
                    m = max(4, int(round(c * N))); a = (m - 1) / (N - 1)
                    pred = a * (A1 - A0) + (1 - a) * (M1 - M0); mc = []
                    for _ in range(300):
                        lab = R.choice(np.flatnonzero(y), m, replace=False); s = np.zeros_like(y); s[lab] = 1
                        mc.append(ap(s, s1) - ap(s, s0))
                    mc = np.array(mc)
                    rows.append(dict(setting="fixed", regime=regime, ties=ties, pi=pi, sep=sep, c=c, m=m, dAP_true=A1 - A0,
                                     pred=pred, mc_mean=mc.mean(), bias=mc.mean() - pred, mc_sd=mc.std(),
                                     sign_agree=float(np.mean(np.sign(mc) == np.sign(A1 - A0)))))
                if ties:
                    continue
                for c in (0.01, 0.1):
                    m = max(4, int(round(c * N))); res = []
                    for _ in range(40):
                        lab = R.choice(np.flatnonzero(y), m, replace=False); s = np.zeros_like(y); s[lab] = 1
                        f = R.integers(0, 2, len(y)); f[lab] = np.arange(m) % 2; z = np.zeros(len(y))
                        for k in (0, 1):
                            tr = f != k
                            z[~tr] = LogisticRegression(class_weight="balanced", max_iter=300).fit(x[tr], s[tr]).decision_function(x[~tr])
                        zr = rankdata(z) / len(z)
                        a1 = ap(y, zr - 0.3 * D) - ap(y, zr)
                        res.append((ap(s, zr - 0.3 * D) - ap(s, zr), a1))
                    res = np.array(res)
                    rows.append(dict(setting="retrained OOF", regime=regime, ties=False, pi=pi, sep=sep, c=c, m=m,
                                     dAP_true=res[:, 1].mean(), mc_mean=res[:, 0].mean(), mc_sd=res[:, 0].std(),
                                     sign_agree=float(np.mean(np.sign(res[:, 0]) == np.sign(res[:, 1])))))
df = pd.DataFrame(rows); df.to_csv("results_v3/puap_sim3.csv", index=False)
pd.set_option("display.width", 250); print(df.round(5).to_string())
