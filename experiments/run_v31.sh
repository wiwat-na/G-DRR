#!/usr/bin/env bash
# PROTOCOL_v3.1 (amends v3: d = 0, seeds 0-8, condition model): confirmatory run on AMLworld HI-Medium and LI-Medium. Run from the repository root.
# raw/HI-Medium_Trans.csv, raw/HI-Medium_Patterns.txt, raw/LI-Medium_Trans.csv, raw/LI-Medium_Patterns.txt
set -e
for ds in hi li; do
  U=$(echo $ds | tr a-z A-Z)
  mkdir -p data_${ds}m results_v3
  # 0. keep days 1-10 only (rows unchanged)
  [ -f raw/${U}-Medium_Trans_10d.csv ] || python prep/00_slice_days.py raw/${U}-Medium_Trans.csv raw/${U}-Medium_Trans_10d.csv 10
  # 1. features (training window days 1-5, validation days 3-7, test days 6-10; same code as Small)
  MULE_LOWMEM=1 MULE_SRC=raw/${U}-Medium_Trans_10d.csv MULE_PAT=raw/${U}-Medium_Patterns.txt MULE_D=./data_${ds}m MULE_R=./results_v3 MULE_TAG=${ds}m \
    bash -c 'python prep/01_prepare.py && python prep/02_features.py && python prep/06a_cache_graph_features.py'
  # 2. PU-only hyper-parameter tuning inside the training window (train days 1-3, evaluate days 4-5; training labels only)
  python prep/16_build_windows.py ./data_${ds}m ./fc_${ds}m_tune_dev train:0:3 val:3:5
  MULE_D=./fc_${ds}m_tune_dev MULE_R=./results_v3 MULE_TEND_DAYS=3 MULE_TVA_DAYS=5 MULE_TSEEDS=100,101,102,103,104 MULE_OUT=_${ds}m \
    python prep/14_tune.py hi
  # 3. confirmatory grid: d = 0 x c {1,5,10,100}% x seeds 0-8; all gate rules + ungated hard baselines
  MULE_DELAYS=0 MULE_DENSITY=1 MULE_D=./data_${ds}m MULE_R=./results_v3 MULE_TAG=${ds}m MULE_TP=./results_v3/tuned_params_hi_${ds}m.json \
    MULE_OUT=_v31_${ds}m python experiments/p3_gate.py full 9 tuned resume
done
# 4. analysis (pre-specified)
python analysis/v31_conditions.py test results_v3 results_v3 results_v31/v31_condition_model.json   # H5, H6
for ds in hi li; do   # H1-H4 of PROTOCOL_v3 on the same runs (v3_test.py reads gatecmp_v3_<ds>)
  cp results_v3/gatecmp_v31_${ds}m.csv results_v3/gatecmp_v3_${ds}.csv; python -c "import pandas as pd, sys; d = pd.read_csv(sys.argv[1]); d[d.gate != '_diag'].to_csv(sys.argv[2], index=False)" results_v3/gatecmp_decisions_v31_${ds}m.csv results_v3/gatecmp_decisions_v3_${ds}.csv
done
python analysis/v3_test.py results_v3 results_v3
