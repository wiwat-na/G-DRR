"""Round-3 second learner (PLAN_round3_2026-12-12): L2 logistic regression with the same call signature as
fit_predict. The standardisation is fitted on the rows of each fit only (no test-window statistics)."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

DEFAULT_C = 0.1


def lr_fit_predict(X, y, Xp, seed, balanced=True, raw=False, hp=None):
    C = float((hp or {}).get("C", DEFAULT_C))
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=C, class_weight="balanced" if balanced else None, max_iter=300, random_state=seed)
    m.fit(np.nan_to_num(sc.transform(X), nan=0.0, posinf=0.0, neginf=0.0), np.asarray(y).astype(int))
    # predict in chunks (engineering change 2026-12-12: the Medium graphs ran out of memory with a single
    # float64 copy of every scored row; the scores are identical)
    out = np.empty(len(Xp))
    for i in range(0, len(Xp), 200_000):
        Z = np.nan_to_num(sc.transform(Xp[i:i + 200_000]), nan=0.0, posinf=0.0, neginf=0.0)
        out[i:i + 200_000] = m.decision_function(Z) if raw else m.predict_proba(Z)[:, 1]
    return out
