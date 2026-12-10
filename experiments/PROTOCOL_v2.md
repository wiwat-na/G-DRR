# Revision protocol (gate comparison), written 2026-12-09 before any revision result was seen

Scope: reviewer points 1 (post-selection), 3 (matched learner), 4 (dependence and sampling), 8 (baselines),
12 (run-level risk), 17 (operational metrics), 2 (SAR labelling). The locked v1 results are kept unchanged.

## Candidates
Gate rules (experiments/gate_v2.py), each applied to two out-of-fold scores of the training window:
`naive` (2-fold naive PU, as in v1) and `bag` (2-fold bagging PU, the learner whose test ranking is re-ranked).

| rule | selection | confirmation |
|---|---|---|
| none | lambda = 0 | - |
| argmax | argmax PU-AP over LAMS | none (plain validation-based selection) |
| v1 | argmax | iid percentile bootstrap, 100 replicates, unlabelled capped at 30,000 (locked v1) |
| iid | argmax | iid percentile bootstrap, B = 2000, same sample as selection |
| block | argmax | block percentile bootstrap, B = 2000 (blocks: Louvain communities / single accounts on PaySim / time steps on Elliptic) |
| simul | max-t simultaneous lower bounds over all lambda > 0, block bootstrap, B = 2000 | built in |
| split | argmax on a random half of the blocks | block bootstrap lower bound on the other half, B = 2000 |

All one-sided at alpha = 0.025. LAMS = {0, .05, .1, .2, .3, .5, 1}.

## Endpoints (unit = one run = dataset x delay x c x seed; Delta = test AUPRC of the re-ranked bagging PU minus bagging PU)
- Primary: run-level downside risk, CVaR_10 = mean of the worst 10% of Delta, per dataset.
- Co-primary: mean Delta at c = 1% (the regime the filter is for).
- Secondary: P(Delta < -0.001); false-open rate = P(gate open and Delta < 0); false-close rate = P(gate closed and
  best lambda on test has Delta > 0.001) (diagnostic only); top-k metrics at 0.1/0.5/1/5% budgets; gain retention vs
  argmax at c = 1%.

## Choice of the revised gate (tuning split only: HI-Small and LI-Small, train 1-3 Sep, evaluate 4-5 Sep, 2 seeds)
Among the rules with a confirmation step (v1, iid, block, simul, split) and the two sources, choose the one with the
highest pooled mean Delta subject to pooled CVaR_10 >= -0.001. If none meets the tolerance, choose the highest
CVaR_10. Ties within 0.0002 go to the simpler rule (order: iid, block, split, simul) and to the naive source.
The chosen rule is written to PROTOCOL_v2_choice.json and hashed with the code before the test run.

## Test run (once)
HI-Small, LI-Small (5 seeds), PaySim (3 seeds), Elliptic (5 seeds), d in {0,1,2}, c in {1,5,10,100}%, every rule
reported. Primary comparison: chosen rule vs argmax and vs v1, paired by run; uncertainty by a bootstrap over seeds
within scenario. No rule is re-chosen after the test run.

## SAR labelling test (test window, after the choice is frozen)
HI-Small and PaySim, d = 1 with activity-dependent delay (MULE_DELAY_DIST=featdep), c in {1,5,10}%, 5/3 seeds,
two selection mechanisms (MULE_SAR=activity, MULE_SAR=sparse; gate_v2.sar_relabel). "sparse" labels positives
outside the dense core more often, which favours the filter in PU-AP and is the adverse case for the gate.
