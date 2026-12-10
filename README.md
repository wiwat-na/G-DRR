# G-DRR: gated density re-ranking for positive-unlabelled fraud detection

Code, results and figures for the paper

> **When Should a Label-Free Density Filter Re-rank Fraud Alerts? A Self-Validated Gate for Positive-Unlabelled Detection.** Wiwat Sriphum and Mehtabhorn Obthong. Submitted to *Applied Soft Computing*, 2026.

Fraud and money-mule detectors are trained with few, late labels, so they are positive-unlabelled (PU) rankers. A label-free density filter that demotes entities in the dense "ordinary" region of the feature space can help such rankers when labels are scarce, but hurts when labels are plentiful and fails when illicit entities sit in dense regions. **G-DRR** decides from training-window PU data alone whether, and how strongly, to apply such a filter:

1. **SMR-FLOPTICS** computes a label-free density rank D(x) on sparse, shifted grids (resolutions 25/50/100, two shifts) of a 2-D PCA embedding.
2. A **graded core penalty** D'(x) = clip((D - q)/(1 - q), 0, 1), with q = 1 - core fraction, penalises only the densest part of the training distribution.
3. The **gate** picks λ in {0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0} by PU average precision of out-of-fold scores and switches the filter on only if the 2.5th percentile of a paired bootstrap of the gain is above zero. The test ranking is rank(f(x)) - λ D'(x). The default in `gdrr/` is the revised rule selected in the paper (Section 5.8): out-of-fold scores of the same learner that is re-ranked, and 2,000 replicates drawn from the same sample used for selection. The bound is a conservative decision threshold, not a confidence interval with guaranteed coverage.

The gate is filter-agnostic: `choose_lambda` accepts any penalty in [0, 1] (kNN, DBSCAN, OPTICS, ...).

## Quick start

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

## Repository layout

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

## Data

The data sets are public and are not redistributed here:

- AMLworld HI-Small and LI-Small (IBM): https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml
- PaySim: https://www.kaggle.com/datasets/ealaxi/paysim1
- Elliptic: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set

## Reproducing the results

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
  title  = {When Should a Label-Free Density Filter Re-rank Fraud Alerts? A Self-Validated Gate for Positive-Unlabelled Detection},
  note   = {Submitted to Applied Soft Computing},
  year   = {2026}
}
```

FLOPTICS itself is described in: Sriphum, W., Wills, G. B., Green, N. G. (2020). FLOPTICS: a novel automated gating technique for flow cytometry data. Proc. COMPLEXIS 2020, 96-102, https://doi.org/10.5220/0009426300960102. Please cite it if you use `experiments/floptics.py`.

## License

MIT (see `LICENSE`).
