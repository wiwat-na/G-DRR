#!/usr/bin/env bash
# Reproduces every P2 result from the raw public data. Run from the repository root.
# Put the raw files in ./raw first (see README):
#   raw/HI-Small_Trans.csv, raw/HI-Small_Patterns.txt, raw/LI-Small_Trans.csv, raw/LI-Small_Patterns.txt,
#   raw/PS_20174392719_1491204439457_log.csv, raw/elliptic_bitcoin_dataset/
# Tuned LightGBM hyper-parameters are in configs/ (prep/14_tune.py re-creates them; see the end of this script).
# Long runs accept "resume" to continue after an interruption.
set -e
mkdir -p raw data results_run results_li results_dev
G=configs
R=./results_run   # new outputs (the PaySim scripts write to ./results under their own names; the shipped CSVs are not overwritten)

## 1. Data preparation
# AMLworld HI-Small
python prep/01_prepare.py
python prep/02_features.py
python prep/06a_cache_graph_features.py
# AMLworld LI-Small (same scripts, other folders)
mkdir -p data_li
MULE_SRC=raw/LI-Small_Trans.csv MULE_PAT=raw/LI-Small_Patterns.txt MULE_D=./data_li MULE_R=./results_li MULE_TAG=li \
  bash -c 'python prep/01_prepare.py && python prep/02_features.py && python prep/06a_cache_graph_features.py'
# PaySim, balance features dropped
python prep/10_paysim_prepare.py raw/PS_20174392719_1491204439457_log.csv --nobal
# Tuning/design split inside the training window (train 1-3 Sep, evaluate 4-5 Sep)
python prep/16_build_windows.py ./data ./fc_tune_dev train:0:3 val:3:5
python prep/16_build_windows.py ./data_li ./fc_li_tune_dev train:0:3 val:3:5

## 2. Main test grids (Sections 5.1-5.3)
MULE_DENSITY=0 MULE_D=./data MULE_R=$R MULE_TP=$G/tuned_params_hi_v2.json MULE_OUT=_v2 python experiments/p2_grid.py full 5 tuned resume
MULE_DENSITY=0 MULE_D=./data_li MULE_R=$R MULE_TAG=li MULE_TP=$G/tuned_params_li_v2.json MULE_OUT=_v2 python experiments/p2_grid.py full 5 tuned resume
MULE_DENSITY=0 MULE_R=$R MULE_TP=$G/tuned_params_paysim_v2.json MULE_OUT=_v2 python experiments/p2_paysim_grid.py nobal 3 tuned resume

## 3. Ablation and sensitivity, 1-day mean delay (Section 5.6)
MULE_DENSITY=1 MULE_D=./data MULE_R=$R MULE_TP=$G/tuned_params_hi_v2.json MULE_DELAYS=1 MULE_OUT=_abl python experiments/p2_ablation.py full 5 tuned resume
MULE_DENSITY=1 MULE_D=./data_li MULE_R=$R MULE_TAG=li MULE_TP=$G/tuned_params_li_v2.json MULE_DELAYS=1 MULE_OUT=_abl python experiments/p2_ablation.py full 5 tuned resume
MULE_DENSITY=1 MULE_R=$R MULE_TP=$G/tuned_params_paysim_v2.json MULE_DELAYS=1 MULE_OUT=_abl python experiments/p2_paysim_ablation.py nobal 3 tuned resume

## 4. Design on the tuning split only (Sections 4.2 and 5.7)
MULE_DENSITY=0 MULE_D=./fc_tune_dev MULE_R=./results_dev MULE_TEND_DAYS=3 MULE_DELAYS=0,1,2 MULE_CS=0.01,0.05,0.1,1.0 MULE_OUT=_hi_gate python experiments/p2_grid_dev.py full 2 resume
MULE_DENSITY=0 MULE_D=./fc_li_tune_dev MULE_R=./results_dev MULE_TAG=li MULE_TEND_DAYS=3 MULE_DELAYS=0,1,2 MULE_CS=0.01,0.05,0.1,1.0 MULE_OUT=_li_gate python experiments/p2_grid_dev.py full 2 resume

## 5. Elliptic with the locked gate (Section 5.4)
python experiments/elliptic_gated.py raw/elliptic_bitcoin_dataset experiments $R/elliptic_gated.csv

## Optional: re-create the tuned hyper-parameters in configs/ (PU-only tuning, 5 tuning seeds)
# MULE_TSEEDS=100,101,102,103,104 MULE_OUT=_v2 python prep/14_tune.py paysim
# MULE_D=./fc_tune_dev MULE_TEND_DAYS=3 MULE_TVA_DAYS=5 MULE_TSEEDS=100,101,102,103,104 MULE_OUT=_v2 python prep/14_tune.py hi
# MULE_D=./fc_li_tune_dev MULE_TEND_DAYS=3 MULE_TVA_DAYS=5 MULE_TSEEDS=100,101,102,103,104 MULE_OUT=_v2 python prep/14_tune.py li
