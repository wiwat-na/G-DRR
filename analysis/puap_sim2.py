"""Items 06-08: exact E[PU-AP] for a fixed ranking (both terms), and fixed-score vs retrained OOF behaviour."""
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap
from sklearn.linear_model import LogisticRegression
from scipy.stats import rankdata
R = np.random.default_rng(0)

def terms(y, s):
    r = rankdata(-s, method="ordinal"); pos = np.flatnonzero(y == 1)
    return ap(y, s), float(np.mean(1.0 / r[pos]))

def make(n, pi, sep, rng):
    y = (rng.random(n) < pi).astype(int)
    x = rng.normal(0, 1, (n, 5)); x[:, 0] += sep * y; x[:, 1] += 0.5 * sep * y
    dens = -np.abs(x[:, 2]) - 0.8 * y + rng.normal(0, 0.5, n)          # positives less dense on average
    q = np.quantile(dens, 0.8); D = np.clip((dens - q) / (dens.max() - q), 0, 1)   # densest 20% penalised
    return x, y, D

rows = []
for pi in (0.005, 0.02):
    for sep in (1.0, 2.0):
        x, y, D = make(20000, pi, sep, R)
        s0 = x[:, 0] + 0.5 * x[:, 1]; s1 = rankdata(s0) / len(s0) - 0.3 * D
        (A0, M0), (A1, M1) = terms(y, s0), terms(y, s1); N = y.sum()
        for c in (0.01, 0.05, 0.1, 1.0):
            m = max(4, int(round(c * N))); a = (m - 1) / (N - 1)
            pred = a * (A1 - A0) + (1 - a) * (M1 - M0)
            mc = []
            for _ in range(400):
                lab = R.choice(np.flatnonzero(y), m, replace=False); s = np.zeros_like(y); s[lab] = 1
                mc.append(ap(s, s1) - ap(s, s0))
            rows.append(dict(setting="fixed", pi=pi, sep=sep, c=c, m=m, a=round(a, 4), dAP_true=A1 - A0, dMRR=M1 - M0,
                             term_AP=a * (A1 - A0), term_MRR=(1 - a) * (M1 - M0), pred_dPUAP=pred, mc_dPUAP=np.mean(mc),
                             mc_sd=np.std(mc), sign_agree=float(np.mean(np.sign(mc) == np.sign(A1 - A0)))))
        # retrained OOF: labels drawn, model refit with 2-fold OOF each draw
        for c in (0.01, 0.1):
            m = max(4, int(round(c * N))); res = []
            for _ in range(60):
                lab = R.choice(np.flatnonzero(y), m, replace=False); s = np.zeros_like(y); s[lab] = 1
                f = R.integers(0, 2, len(y)); f[lab] = np.arange(m) % 2; z = np.zeros(len(y))
                for k in (0, 1):
                    tr = f != k; z[~tr] = LogisticRegression(class_weight="balanced", max_iter=300).fit(x[tr], s[tr]).decision_function(x[~tr])
                zr = rankdata(z) / len(z)
                (a0, m0), (a1, m1) = terms(y, zr), terms(y, zr - 0.3 * D)
                a = (m - 1) / (N - 1)
                res.append((ap(s, zr - 0.3 * D) - ap(s, zr), a1 - a0, a * (a1 - a0) + (1 - a) * (m1 - m0)))
            res = np.array(res)
            rows.append(dict(setting="retrained OOF", pi=pi, sep=sep, c=c, m=m, a=round(a, 4), dAP_true=res[:, 1].mean(),
                             pred_dPUAP=res[:, 2].mean(), mc_dPUAP=res[:, 0].mean(), mc_sd=res[:, 0].std(),
                             sign_agree=float(np.mean(np.sign(res[:, 0]) == np.sign(res[:, 1])))))
df = pd.DataFrame(rows); pd.set_option("display.width", 250)
print(df.round(5).to_string()); df.to_csv("results_v3/puap_sim2.csv", index=False)
