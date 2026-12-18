# G-DRR: when density re-ranking helps or harms positive-unlabelled fraud detection

Code, protocols and run-level results for the paper

> **Predicting when density re-ranking helps or harms positive-unlabelled fraud detection: a pre-specified test on unseen transaction graphs.** Wiwat Sriphum and Mehtabhorn Obthong. Submitted to *Machine Learning with Applications*, 2026.

Release v1.1.0 is the version that matches the submitted manuscript. Archive (all versions): https://doi.org/10.5281/zenodo.25038251. How to cite: see `CITATION.cff`.

The paper asks when a label-free density penalty, applied to a positive-unlabelled (PU) fraud ranker, improves or degrades the alert ranking, and whether this can be predicted from training-window data before deployment. It has a development stage (HI-Small, LI-Small, PaySim, Elliptic; 144 runs) and a confirmatory stage on two larger AMLworld graphs (HI-Medium, LI-Medium; 72 runs) run once under an internally frozen protocol.

## This version (v1.1.0, manuscript submitted to MLWA): where things are

| Item | Path |
|---|---|
| Frozen protocol v3 and amendment v3.1 (hypotheses H1-H5, rules R/Rc/LR) | `experiments/PROTOCOL_v3.md`, `PROTOCOL_v3_frozen.sha256`, `PROTOCOL_v3.1.md`, `PROTOCOL_v3.1_frozen.sha256` (`sha256sum -c`) |
| Run scripts (development and confirmatory, no delay, seeds 0-8) | `experiments/p3_gate.py`, `p3_paysim.py`, `p3_elliptic.py`, `diag_v31.py`, `run_v31.sh`, `run_v31_resume.sh` |
| Frozen condition model (rule LR) and development runs | `results_v31/v31_condition_model.json`, `results_v31/v31_dev_runs.csv`, `results_v31/v31_dev_lodo.csv` |
| Confirmatory per-run results | `results_v3/gatecmp_v31_{him,lim}.csv`, `gatecmp_decisions_v31_{him,lim}.csv`, `v31_test_runs.csv` |
| Pre-specified analyses (Tables 3 and 5) | `analysis/v31_conditions.py`, `analysis/v3_test.py` -> `results_v3/v31_test_conditions.json`, `v3_hypotheses.json` |
| Descriptive tables written after the confirmatory run (Tables 1, 2, 4) | `analysis/v31_cond_tables.py`, `analysis/v31_tables.py` -> `results_v3/v31_cond_tables.csv`, `v31_tables_medium.csv` |
| Expected PU average precision: Monte Carlo checks (Section 3) | `analysis/puap_check.py`, `analysis/puap_sim2.py` -> `results_v3/puap_sim2.csv` |
| Exploratory fixed-count and matched graded-kNN runs (Appendix E) | `experiments/PLAN_exploratory_2026-12-11.md` (hashed before running), `experiments/p3_fixed.py`, `run_fixed.sh`, `analysis/fx_summary.py`, `analysis/fx_appendix.py` (Tables E1-E2) -> `results_fx/` |
| Figures 1-2 (script names kept from an earlier draft) | `analysis/fig_eswa_pipeline.py`, `analysis/fig_eswa_effects.py` |
| Engineering log (one change after the freeze) | `results_v31/ENGINEERING_LOG.md` |
| Round 3 (12 Dec 2026, exploratory, hashed before running): second learner (Section 6.5, Table 7), feature-dependent labelling (Appendix F), Elliptic local-only features (Appendix D), extended PU-AP simulation (Section 3) | `experiments/PLAN_round3_2026-12-12.md` + `.sha256`, `PLAN_round3_addendum.sha256`; `experiments/lr_learner.py`, `p4_aml.py`, `p4_paysim.py`, `p4_elliptic.py`, `p4_elliptic_local.py`, `prep/15_tune_lr.py`, `run_round3.sh`, `run_round3_local.sh`; `analysis/r3_learner_tables.py`, `r3_learner_md.py`, `r3_sar.py`, `puap_sim3.py`; per-run outputs in `results_r3/`, tables in `results_v31/r3_learner.{csv,md}`, `results_v31/r3_sar.csv` |

Commands (from the repository root, after the per-run CSVs exist):

```bash
python analysis/v31_cond_tables.py results_v3/v31_cond_tables.csv
python analysis/v31_tables.py results_v3 results_v31/v31_condition_model.json results_v3/v31_tables_medium.csv
python analysis/puap_sim2.py
python analysis/fx_summary.py results_fx results_fx results_fx/fx
python analysis/r3_learner_tables.py results_v31/r3_learner; python analysis/r3_learner_md.py results_v31/r3_learner.csv
python analysis/r3_sar.py results_v31 results_r3 results_v31/r3_sar
python analysis/puap_sim3.py
python analysis/fig_eswa_effects.py; python analysis/fig_eswa_pipeline.py
```

The shell scripts record the directories of our own run environment; change the `cd` paths to your layout. AMLworld HI-Medium and LI-Medium (`HI-Medium_Trans.csv`, `LI-Medium_Trans.csv` and the pattern files) come from the same Kaggle dataset as the Small graphs; only days 1-10 are used.

### Verifying the frozen files

From the repository root: `sha256sum -c experiments/PROTOCOL_v3.1_frozen.sha256` and `sha256sum -c experiments/PLAN_round3_addendum.sha256`. Expected results: every file matches except `prep/14_tune.py` (a switch that skips tuning of two unused learners, added after the freeze; see `results_v31/ENGINEERING_LOG.md`), and the four `raw/*Medium*` data files, which are not redistributed. In `PROTOCOL_v3_frozen.sha256`, `experiments/p3_gate.py` also differs, because one row recording the three observables was added before the v3.1 freeze, which covers the version used. The older manifests (`PROTOCOL_v2*`, run from `experiments/`, and `PLAN_round3_2026-12-12.sha256`) record files that were later amended; the amendments are logged in those protocols, in the engineering log and in the addendum manifest.

## Earlier version (gated re-ranker, Applied Soft Computing draft)

The rest of this README describes the earlier version of the study, whose code is kept unchanged so that its hashed protocols still verify.

### Quick start

```bash
pip install -r requirements.txt
python examples/quickstart.py
python -m pytest -q tests      # unit tests (needs pytest): density score, penalty, gate, re-ranking
```

```python
from gdrr import SMRFLOPTICS, graded_penalty, choose_lambda, rerank
af = SMRFLOPTICS(core_frac=0.2).fit(Z_train)                  # 2-D embedding of training features, no labels
pen_tr = graded_penalty(af.density(Z_train)[0], 0.2)
lam, info = choose_lambda(z_oof, s_train, pen_tr)               # z_oof: out-of-fold PU scores, s_train: PU labels
ranking = rerank(test_scores, graded_penalty(af.density(Z_test)[0], 0.2), lam)
```

### Repository layout

| Path | Contents |
|---|---|
| `gdrr/` | Clean implementation: SMR-FLOPTICS density, graded penalty, gate, re-ranking |
| `tests/` | Unit tests of `gdrr/` on small synthetic data (`python -m pytest -q tests`) |
| `prep/` | Data preparation: transaction and graph (SIGN) features for AMLworld, PaySim features, tuning-split windows, PU-only hyper-parameter tuning |
| `experiments/` | Exact scripts that produced the paper's results, with the shared helpers they import: `common.py` (data loading, PU learners, metrics), `delays.py` (label-delay simulation), `floptics.py` (FLOPTICS, Sriphum et al., 2020), `density_filters.py` (kNN/DBSCAN/OPTICS baselines), `gnn.py` (SIGN features). `p2_grid.py` and `adaptive_floptics.py` are the configuration locked before any test result was computed; `LOCKED_2026-12-08.sha256` holds their hashes (`sha256sum -c`) |
| `analysis/` | Summary tables, statistics and figure scripts |
| `results/` | All result CSVs used in the paper (`results/dev/`: tuning-split runs used for design; `results/p0_baselines/`: BaggingPU and ungated density-baseline runs behind Table 6) |
| `experiments/PROTOCOL_v2*` | Revision protocol for the comparison of gate rules (Section 5.8) and the SAR experiment (Section 5.9), written and hashed before any test run (`PROTOCOL_v2_frozen.sha256`, with logged amendments); `PROTOCOL_v2_choice.json` is the rule chosen on the tuning split |
| `figures/` | Figures 1-4 (PNG and PDF) |
| `configs/` | PU-only tuned LightGBM hyper-parameters per dataset |

"AFL" in the experiment scripts and CSVs is the working name of SMR-FLOPTICS; `BaggingPU+AFL-gated` is G-DRR.

### Data

The data sets are public and are not redistributed here:

- AMLworld HI-Small and LI-Small (IBM): https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml
- PaySim: https://www.kaggle.com/datasets/ealaxi/paysim1
- Elliptic: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set

### Reproducing the results

Everything needed is in this repository. Put the raw files in `./raw` (`HI-Small_Trans.csv`, `HI-Small_Patterns.txt`, `LI-Small_Trans.csv`, `LI-Small_Patterns.txt`, the PaySim CSV and the `elliptic_bitcoin_dataset/` folder), then run from the repository root:

```bash
bash experiments/run_all.sh
```

The script prepares the features (`prep/`), runs the main grids, the ablation, the tuning-split design runs and the Elliptic experiment, and writes new CSVs to `results_run/`, `results_dev/` and `results/` under names that do not overwrite the shipped ones. The full run takes many CPU hours; each step can be run on its own. The tuned hyper-parameters in `configs/` were obtained on the training window only; the commented lines at the end of the script re-create them. Summary tables and figures from the shipped CSVs:

```bash
python analysis/final_tables.py      # Tables 2-4 -> results/summary_v1.csv
python analysis/abl_summary.py       # Table 7 -> results/ablation_summary.csv
python analysis/p0_density.py        # Table 6
python analysis/figs.py              # Figures 1-3
python analysis/fig4.py <elliptic_dir>   # Figure 4
(cd results/revision && python ../../analysis/gatecmp_choose.py)   # rule choice on the tuning split
python analysis/gatecmp_test.py results/revision results/revision   # Table 8 (Section 5.8)
python analysis/gatecmp_test.py results/revision results/revision sar   # Table 9 (Section 5.9)
```

Revision experiments (gate comparison and SAR labelling): `experiments/p2_gate_compare.py`, `p2_paysim_gate_compare.py`, `elliptic_gate_compare.py` (rules in `gate_v2.py`); per-run outputs in `results/revision/`.

Multi-threaded LightGBM is not bit-for-bit deterministic, so re-runs can differ slightly at the lowest label fraction.

## Citation

```bibtex
@unpublished{gdrr2026,
  author = {Sriphum, Wiwat and Obthong, Mehtabhorn},
  title  = {When does density re-ranking help or harm positive-unlabelled fraud detection? A theory-supported empirical study},
  note   = {Submitted to Expert Systems with Applications},
  year   = {2026}
}
```

FLOPTICS itself is described in: Sriphum, W., Wills, G. B., Green, N. G. (2020). FLOPTICS: a novel automated gating technique for flow cytometry data. Proc. COMPLEXIS 2020, 96-102, https://doi.org/10.5220/0009426300960102. Please cite it if you use `experiments/floptics.py`.

## License

MIT (see `LICENSE`).
