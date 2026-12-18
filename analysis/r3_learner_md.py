"""Markdown table for the learner comparison (input: csv from r3_learner_tables.py)."""
import sys, pandas as pd, numpy as np
T = pd.read_csv(sys.argv[1]); k = lambda v: "–" if pd.isna(v) else f"{v*1e3:+.2f}".replace("-", "−")
L = ["| Graph | Labels | LightGBM: base AP | LightGBM: helped, mean change [95% CI] | Logistic: base AP | Logistic: helped, mean change [95% CI] |",
     "|---|---|---|---|---|---|"]
for r in T.itertuples():
    lab = (f"c = {float(r.setting[2:])*100:g}%" if r.setting.startswith("c=") else f"n = {r.setting[2:]}")
    def cell(p):
        h = getattr(r, f"{p}_help")
        if pd.isna(h): return "–", "–"
        return f"{getattr(r, f'{p}_base'):.3f}", f"{int(h)}/9, {k(getattr(r, f'{p}_mean'))} [{k(getattr(r, f'{p}_lo'))}, {k(getattr(r, f'{p}_hi'))}]"
    a, b = cell("lgbm"); c, d = cell("lr")
    L.append(f"| {r.graph} | {lab} | {a} | {b} | {c} | {d} |")
print("\n".join(L))
