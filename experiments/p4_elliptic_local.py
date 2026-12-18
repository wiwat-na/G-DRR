"""ROUND 3 (audit M15, addendum to PLAN_round3 written 2026-12-12 before running): Elliptic with the 93 local
features only (feature columns 2-94; the 72 one-hop aggregated features are dropped). Everything else is
p4_elliptic.py unchanged (LightGBM unless MULE_LEARNER=lr). Usage as p4_elliptic.py."""
import os, sys
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "p4_elliptic.py")).read()
a = "X = feat.iloc[:, 2:].values.astype(np.float32)"
assert a in src
src = src.replace(a, "X = feat.iloc[:, 2:95].values.astype(np.float32); print('local features only', X.shape, flush=True)")
exec(compile(src, "p4_elliptic_local.py", "exec"))
