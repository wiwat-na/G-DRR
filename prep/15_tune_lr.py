"""ROUND 3 (PLAN_round3_2026-12-12): 14_tune.py with the learner swapped for L2 logistic regression.
Same windows, tuning seeds, PU labels and PU-AUROC criterion; grid C in {0.01, 0.1, 1}; default C = 0.1.
Run with MULE_TUNE_CORE=1 (only Naive and BaggingPU are tuned). Output: tuned_params_<ds><MULE_OUT>.json
usage: python 15_tune_lr.py [hi|paysim]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'experiments'))
src = open(os.path.join(HERE, '14_tune.py')).read()
REPL = [
    ('DEFAULT = dict(num_leaves=63, rounds=200)', 'DEFAULT = dict(C=0.1)'),
    ('GRID = [dict(num_leaves=nl, rounds=r) for nl in (15, 63, 255) for r in (100, 300)]', 'GRID = [dict(C=v) for v in (0.01, 0.1, 1.0)]'),
    ('''def fit(X, y, Xp, seed, hp, balanced=False):
    hp = dict(hp); rounds = hp.pop("rounds")''', '''def fit(X, y, Xp, seed, hp, balanced=False):
    from lr_learner import lr_fit_predict
    return lr_fit_predict(X, y, Xp, seed, balanced=balanced, hp=hp)
    hp = dict(hp); rounds = hp.pop("rounds")'''),
    ('''            a = g.groupby(["num_leaves", "rounds"]).pu_auroc.mean().idxmax()
            best.setdefault(m, {})[str(c)] = dict(num_leaves=int(a[0]), rounds=int(a[1]))''',
     '''            a = g.groupby("C").pu_auroc.mean().idxmax()
            best.setdefault(m, {})[str(c)] = dict(C=float(a))'''),
]
for a, b in REPL:
    assert a in src, a[:60]
    src = src.replace(a, b)
os.environ.setdefault("MULE_TUNE_CORE", "1")
exec(compile(src, "15_tune_lr.py", "exec"))
