# Engineering log (PROTOCOL_v3.1, after the freeze at 13:04Z)

- 2026-12-10 ~14:00Z. Background jobs in this container are killed when the agent turn ends; the first HI-Medium tuning
  attempt died after 4 of 90 configurations. Tuning restarts with its own (c, seed) resume.
- 2026-12-10 ~14:00Z. prep/14_tune.py: new switch MULE_TUNE_CORE=1 skips fitting Spy2step and InvFL-hard during tuning.
  Their tuned parameters are not read by experiments/p3_gate.py (which uses hp("Naive") and hp("BaggingPU") only).
  Naive and BaggingPU are fitted first in each configuration from a generator re-seeded per configuration
  (rs = default_rng(seed)), so their draws, scores and selected parameters are unchanged by the switch (structural
  argument; LightGBM multi-thread non-determinism aside). Halves the tuning time. No test label is read.
  The skipped methods get the default parameters in the json (unused).
- Prep steps 0-1 (slice, 01/02/06a) are not re-run when their outputs exist (experiments/run_v31_resume.sh).
- Check: the first four configurations after the switch gave the same validation PU-AUROC for Naive and BaggingPU (to 4 decimals) as the killed run (run_v31.log vs run_v31b.log).

## 2026-12-12 (round 3, after the PLAN_round3 hash)
- experiments/lr_learner.py: prediction now in chunks of 200,000 rows. The HI/LI-Medium logistic tuning was killed for
  lack of memory (one float64 copy of every scored row). The fitted model and the scores are unchanged; the Small,
  PaySim and Elliptic logistic runs had already finished with the unchunked version.
