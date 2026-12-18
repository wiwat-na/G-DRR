# PROTOCOL v3.1 — amendment to PROTOCOL_v3 (written 2026-12-10, before any Medium file was opened)

PROTOCOL_v3.md was frozen at 2026-12-10T08:39:41Z (PROTOCOL_v3_frozen.sha256). The four Medium files were downloaded
at 09:08Z and have not been read. On 2026-12-10 the authors changed the research question of the paper. This
amendment records every change; everything not mentioned here stays as in PROTOCOL_v3.md.

## Research question (new)
Under what conditions does density-based re-ranking improve or degrade a positive-unlabelled fraud ranker, and can
these conditions be identified from training-window data before deployment? The gate is evaluated as a safeguard.

## Changes to the confirmatory runs on HI-Medium and LI-Medium
1. Label delay is removed from the design: d = 0 only (labels of training-window positives are available at the cut-off,
   a fraction c of them is reported). Seeds 0-8 (9 seeds) instead of 0-2, so the number of runs per dataset (36)
   and the compute stay the same: c in {1, 5, 10, 100}% x 9 seeds.
2. Every run also records the pre-deployment observables of experiments/diag_v31.py (a "_diag" row in the decisions
   file). They use training-window PU labels and the label-free density penalty only.
3. H1-H4 of PROTOCOL_v3 are kept unchanged and computed on these 72 runs.

## Development data for the condition model (all of it seen in earlier rounds; disclosed as such)
HI-Small, LI-Small, PaySim and Elliptic, d = 0, seeds 0-8, c in {1, 5, 10, 100}% (144 runs), produced with
experiments/p3_gate.py, p3_paysim.py and p3_elliptic.py (same learners, tuned parameters and windows as before).
Earlier results with d in {1, 2} are reported only in an appendix and are not used here.

## Condition rules (fixed before the Medium data are opened)
- Outcome per run: delta_g = AUPRC(bagging PU + ungated graded penalty, lambda = 0.3) - AUPRC(bagging PU), test window;
  "help" = delta_g > 0.
- Observables: number of labelled positives n_lab; labelled-positive core enrichment (share of labelled positives in
  the graded core divided by the core coverage of all training candidates); bagging out-of-fold PU-AP gain at lambda 0.3.
- PRIMARY rule R: re-rank (lambda = 0.3) iff enrichment <= 1 AND n_lab < 50; otherwise do not re-rank.
  Rationale: the filter demotes the dense core, so it cannot help when known positives are over-represented there;
  and re-ranking helps only while the learner is weak (few labels). 50 = smallest help/harm crossover in the
  development data (HI-Small); the most conservative choice.
- Secondary rule Rc: same with c <= 1% instead of n_lab < 50 (the development data cannot separate count from fraction;
  Medium can, because it has more positives at the same c).
- Secondary model LR: logistic regression (L2, C = 1) on standardised log10 n_lab, enrichment and PU-AP gain, fitted
  on all 144 development runs (results_v31/v31_condition_model.json).
- Disclosure: the LR model was specified first. Its leave-one-dataset-out result on the development data was poor
  (pooled AUROC 0.58; it re-ranked Elliptic at c = 1% because no other development dataset has enrichment > 1), so
  rule R was added and made primary after seeing the development results and before any Medium file was read.
  Development results of R (all four datasets, no fitting except T): balanced accuracy 0.77, CVaR10 of the rule 0 on
  every dataset (results_v31/v31_dev_lodo.csv).

## New hypotheses on Medium (pre-specified)
- H5 (conditions are identifiable before deployment): balanced accuracy of rule R for "help" on the 72 Medium runs,
  pooled, with a one-sided 95% seed-bundle bootstrap lower bound (2,000 replicates, bundles within dataset) > 0.5.
  If one class has fewer than 3 runs, H5 is reported as not testable and accuracy and mean delta are reported instead.
- H5a (descriptive): mean delta_g in runs with enrichment > 1 (none expected on AMLworld; reported if any).
- H6 (descriptive, no test): mean and CVaR10 of delta for rule R, Rc, LR, always re-ranking and the gate (bag/iid),
  per dataset; AUROC of LR with its bootstrap lower bound.
If H5 fails, the paper says the conditions found on the development data did not transfer to unseen data.

## Order of work (binding)
1. Development runs (results_v31/run_dev.sh). 2. python analysis/v31_conditions.py dev <dev_dir> results_v31.
3. Hash the model json, this file and all code into PROTOCOL_v3.1_frozen.sha256. 4. Only then read the Medium files
   (experiments/run_v31.sh). 5. python analysis/v31_conditions.py test ... once, and analysis/v3_test.py once.
