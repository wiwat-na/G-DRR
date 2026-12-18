# Exploratory experiments after the v3.1 confirmatory analysis (written 2026-12-11, before running them)

Status: EXPLORATORY. All four graphs below have been seen (HI/LI-Medium after the confirmatory analysis), so nothing here
is confirmatory, and nothing here changes a v3.1 result or rule.

E1 (reviewer item 17, count vs fraction). HI-Small, LI-Small, HI-Medium, LI-Medium; d = 0; exactly n in {25, 50, 100}
labelled positives drawn uniformly (rng 9000 + 100*seed + n); seeds 0-8; 108 runs. Hyper-parameters: the tuned
values for c = 1%. No gate (MULE_NOGATE=1). Outcome: delta_g (graded shifted-grid penalty, lambda = 0.3) per run.
Question: at a fixed count, does the sign of delta_g agree between Small and Medium graphs (count explains) or not
(graph size / fraction matters)? Reported: help count of 9 and mean delta_g per graph x n, with the fixed-fraction
results (c = 1%) beside them. No hypothesis test.

E2 (reviewer item 04, matched estimator). In the same 108 runs: a graded kNN penalty with the same embedding, the same
core fraction, the same clip rule and the same lambda grid (kNN2-graded; density = minus the distance to the 50th
neighbour among 100,000 reference points). Reported: delta per lambda for both penalties, side by side.

Code: experiments/p3_fixed.py (copy of p3_gate.py with MULE_NLAB and the kNN-graded rows); run script
experiments/run_fixed.sh. Hashes in PLAN_exploratory_2026-12-11.sha256.
