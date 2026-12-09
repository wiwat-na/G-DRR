"""Synthetic demo: a dense 'ordinary' blob, sparse positives, a weak PU scorer, and the gate."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gdrr import SMRFLOPTICS, graded_penalty, choose_lambda, rerank

rng = np.random.default_rng(0)
n0, n1 = 20_000, 300
X = np.vstack([rng.normal(0, 0.5, (n0, 5)), rng.normal(0, 3.0, (n1, 5))])   # positives are spread out
y = np.r_[np.zeros(n0), np.ones(n1)].astype(int)
s = (y == 1) & (rng.random(len(y)) < 0.05)                                    # 5% of positives labelled
Z = PCA(2, random_state=0).fit_transform(X)
af = SMRFLOPTICS(core_frac=0.2).fit(Z)
pen = graded_penalty(af.density(Z)[0], 0.2)
z = cross_val_predict(LogisticRegression(class_weight="balanced", max_iter=1000), X[:, :2], s, cv=2, method="decision_function")
lam, info = choose_lambda(z, s, pen)
print("lambda", lam, info)
