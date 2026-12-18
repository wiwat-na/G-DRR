# PROTOCOL v3: confirmatory evaluation of the gate on unseen data (AMLworld HI-Medium, LI-Medium)

Written 2026-12-10, before the HI-Medium and LI-Medium files were downloaded or opened by the analysts.
Hashed in PROTOCOL_v3_frozen.sha256 together with all code that will be run. Any later change is logged as a
dated amendment with a new hash and a reason; no amendment may change a rule, an endpoint or a threshold below.

## Status of earlier evidence
- v1 (locked 2026-12-08) and the v2 gate comparison (frozen 2026-12-09) were run on the Small test windows, after the
  v1 test results had been seen. They are reported as retrospective comparisons, not as independent validation.
- v3 is the only confirmatory test. Its data (HI-Medium, LI-Medium) have not been used for any design decision.

## Data and windows (fixed before opening the data)
- Same generator family as the Small graphs, different simulation (larger, different accounts and laundering draws).
- Windows are fixed by calendar offset from the first timestamp, exactly as for Small: training days 1-5,
  validation (tuning) days 3-7 restricted to training labels, test days 6-10. Data after day 10 are not loaded for
  modelling. If fewer than 10 full days exist, the test window is shortened to the available days and this is reported.
- Features, PU learners, delay simulation and density penalty: identical code and settings to the Small runs
  (prep/ and experiments/ as hashed). LightGBM hyper-parameters are re-tuned per dataset with prep/14_tune.py, which
  uses training-window PU labels only. No test label is read before all runs below have finished.

## Processing steps for the larger files (fixed before opening the data)
- prep/00_slice_days.py keeps rows with first-timestamp <= ts < first-timestamp + 10 days, unchanged, before any other
  step (rows after day 10 are never used by the design, so this changes no modelling input; checked on HI-Small).
- prep/01_prepare.py runs with MULE_LOWMEM=1 (pyarrow strings, dictionary encoding of accounts). On HI-Small its
  outputs are identical to the default path (all columns compared).
- Any further change needed only to fit memory or time must leave outputs identical on HI-Small (checked and logged in
  results_v3/ENGINEERING_LOG.md) and must not read test labels. Changes to the design, rules or endpoints are not allowed.
- Fallback: if LI-Medium cannot be processed within the container limits, HI-Medium alone is the confirmatory test
  (H1 then uses HI-Medium only) and this is reported. If neither can be processed, no confirmatory claim is made.

## Scenarios
- Mean reporting delay d in {0, 1, 2} days (exponential), label fraction c in {1%, 5%, 10%, 100%}, seeds {0, 1, 2}:
  36 paired runs per dataset, 72 in total. (3 seeds instead of 5 because of compute; fixed now.)

## Rules evaluated (all from experiments/gate_v2.py, unchanged)
- PRIMARY: bagging out-of-fold scores + iid one-sided 2.5% percentile bound, B = 2,000, same sample as selection
  ("bag/iid"; chosen on the tuning split under v2, PROTOCOL_v2_choice.json). No other rule can become primary.
- Comparators: never re-rank (lambda = 0); bag/argmax; naive/argmax; naive/v1 (locked v1 rule); bag/simul; bag/split;
  ungated hard inverted-FLOPTICS demotion (InvFL-hard); ungated graded penalty with lambda = 0.3.

## Endpoints and decision criteria (pre-specified)
Delta = AUPRC(re-ranked) - AUPRC(bagging PU), per run, on test candidates (accounts not labelled in training).
CVaR10 = mean of the worst ceil(0.1 n) run-level Delta values.
- H1 (confirmation beats plain validation-based selection): CVaR10(bag/iid) - CVaR10(bag/argmax) > 0, pooled over
  both datasets; one-sided 95% paired bootstrap interval excluding 0. Resampling unit: seed bundles (all scenarios of a
  seed together) within dataset, 2,000 replicates.
- H2 (risk tolerance): CVaR10(bag/iid) >= -0.001 and P(Delta < -0.001) <= 0.10, per dataset. Reported as pass/fail.
- H3 (minimum useful gain): mean Delta of bag/iid at c = 1% > 0, per dataset.
- H4 (downside vs ungated filter): worst label-fraction mean Delta of bag/iid > that of InvFL-hard, per dataset.
If H2 fails, the paper states that the gate reduces downside relative to ungated demotion but does not meet the stated
risk tolerance; it does not call the method safe.

## Secondary (descriptive, no hypothesis)
Mules lost/gained in the top 0.1/0.5/1/5% (net change in true positives), open rate, false-open rate (joint: open and
Delta < 0; conditional: given open), false-close rate (closed while best lambda gives Delta > 0.001), mean Delta by c and
by d, correlation and sign agreement of training PU-AP gain vs test Delta, gate time, realised graded coverage.

## Reporting
All 72 runs are reported, including failures. Per-run candidate gains for every lambda are saved even when a gate is
closed. Results are written to results_v3/ and summarised by analysis/v3_test.py (hashed before the data are opened).
