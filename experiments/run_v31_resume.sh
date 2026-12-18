#!/usr/bin/env bash
# Same steps as run_v31.sh; skips prep steps whose outputs exist (engineering, see results_v31/ENGINEERING_LOG.md)
set -e
for ds in hi li; do
  U=$(echo $ds | tr a-z A-Z)
  mkdir -p data_${ds}m results_v3
  [ -f raw/${U}-Medium_Trans_10d.csv ] || python prep/00_slice_days.py raw/${U}-Medium_Trans.csv raw/${U}-Medium_Trans_10d.csv 10
  if [ ! -f data_${ds}m/prep.done ]; then
    MULE_LOWMEM=1 MULE_SRC=raw/${U}-Medium_Trans_10d.csv MULE_PAT=raw/${U}-Medium_Patterns.txt MULE_D=./data_${ds}m MULE_R=./results_v3 MULE_TAG=${ds}m \
      bash -c 'python prep/01_prepare.py && python prep/02_features.py && python prep/06a_cache_graph_features.py'
    touch data_${ds}m/prep.done
  fi
  [ -d fc_${ds}m_tune_dev ] || python prep/16_build_windows.py ./data_${ds}m ./fc_${ds}m_tune_dev train:0:3 val:3:5
  [ -f results_v3/tuned_params_hi_${ds}m.json ] || MULE_TUNE_CORE=1 MULE_D=./fc_${ds}m_tune_dev MULE_R=./results_v3 MULE_TEND_DAYS=3 MULE_TVA_DAYS=5 MULE_TSEEDS=100,101,102,103,104 MULE_OUT=_${ds}m \
    python prep/14_tune.py hi resume
  MULE_DELAYS=0 MULE_DENSITY=1 MULE_D=./data_${ds}m MULE_R=./results_v3 MULE_TAG=${ds}m MULE_TP=./results_v3/tuned_params_hi_${ds}m.json \
    MULE_OUT=_v31_${ds}m python experiments/p3_gate.py full 9 tuned resume
done
touch results_v3/grid.done
