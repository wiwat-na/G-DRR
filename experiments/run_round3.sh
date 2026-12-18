#!/usr/bin/env bash
# ROUND 3 (PLAN_round3_2026-12-12.md). Usage: bash run_round3.sh small|medium|sar
# small: Small AMLworld graphs, PaySim, Elliptic from /home/user/p0rep; medium: HI/LI-Medium from /home/user/v31run.
G=/home/user/G-DRR
case "$1" in
small)
  cd /home/user/p0rep; mkdir -p results_r3
  [ -f results_r3/tuned_params_hi_lr.json ] || MULE_D=./fc_tune MULE_R=./results_r3 MULE_TEND_DAYS=3 MULE_TVA_DAYS=5 MULE_TSEEDS=100,101,102,103,104 MULE_OUT=_lr python $G/prep/15_tune_lr.py hi > results_r3/tune_hi.log 2>&1
  [ -f results_r3/tuned_params_li_lr.json ] || MULE_D=./fc_li_tune MULE_R=./results_r3 MULE_TEND_DAYS=3 MULE_TVA_DAYS=5 MULE_TSEEDS=100,101,102,103,104 MULE_OUT=_lr python $G/prep/15_tune_lr.py li > results_r3/tune_li.log 2>&1
  [ -f results_r3/tuned_params_paysim_lr.json ] || MULE_R=./results_r3 MULE_TSEEDS=100,101,102,103,104 MULE_OUT=_lr python $G/prep/15_tune_lr.py paysim > results_r3/tune_paysim.log 2>&1
  MULE_LEARNER=lr MULE_NLABS=0,25,50,100 MULE_DELAYS=0 MULE_NOGATE=1 MULE_DENSITY=1 MULE_D=./data MULE_R=./results_r3 \
    MULE_TP=./results_r3/tuned_params_hi_lr.json MULE_OUT=_lr_hi python $G/experiments/p4_aml.py full 9 tuned resume >> results_r3/lr_hi.log 2>&1
  MULE_LEARNER=lr MULE_NLABS=0,25,50,100 MULE_DELAYS=0 MULE_NOGATE=1 MULE_DENSITY=1 MULE_D=./data_li MULE_R=./results_r3 MULE_TAG=li \
    MULE_TP=./results_r3/tuned_params_li_lr.json MULE_OUT=_lr_li python $G/experiments/p4_aml.py full 9 tuned resume >> results_r3/lr_li.log 2>&1
  MULE_LEARNER=lr MULE_DELAYS=0 MULE_DENSITY=1 MULE_R=./results_r3 MULE_TP=./results_r3/tuned_params_paysim_lr.json MULE_OUT=_lr \
    python $G/experiments/p4_paysim.py nobal 9 tuned resume >> results_r3/lr_paysim.log 2>&1
  MULE_LEARNER=lr MULE_DELAYS=0 MULE_NSEED=9 python $G/experiments/p4_elliptic.py /home/user/data/elliptic/elliptic_bitcoin_dataset $G/experiments \
    results_r3/gatecmp_lr_elliptic.csv resume >> results_r3/lr_elliptic.log 2>&1
  touch results_r3/small.done ;;
medium)
  cd /home/user/v31run; mkdir -p results_r3
  for ds in hi li; do
    [ -f results_r3/tuned_params_hi_${ds}m_lr.json ] || MULE_D=./fc_${ds}m_tune_dev MULE_R=./results_r3 MULE_TEND_DAYS=3 MULE_TVA_DAYS=5 \
      MULE_TSEEDS=100,101,102,103,104 MULE_OUT=_${ds}m_lr python prep/15_tune_lr.py hi > results_r3/tune_${ds}m.log 2>&1
    MULE_LEARNER=lr MULE_NLABS=0,25,50,100 MULE_DELAYS=0 MULE_NOGATE=1 MULE_DENSITY=1 MULE_D=./data_${ds}m MULE_R=./results_r3 MULE_TAG=${ds}m \
      MULE_TP=./results_r3/tuned_params_hi_${ds}m_lr.json MULE_OUT=_lr_${ds}m python experiments/p4_aml.py full 9 tuned resume >> results_r3/lr_${ds}m.log 2>&1
  done
  touch results_r3/medium.done ;;
sar)
  cd /home/user/p0rep; mkdir -p results_r3
  for mode in sparse dense; do
    MULE_SAR=$mode MULE_CS=0.1,0.05,0.01 MULE_DELAYS=0 MULE_DENSITY=0 MULE_D=./data MULE_R=./results_r3 \
      MULE_TP=./results/tuned_params_hi_v2.json MULE_OUT=_sar${mode}_hi python $G/experiments/p4_aml.py full 9 tuned resume >> results_r3/sar_${mode}_hi.log 2>&1
    MULE_SAR=$mode MULE_CS=0.1,0.05,0.01 MULE_DELAYS=0 MULE_DENSITY=0 MULE_D=./data_li MULE_R=./results_r3 MULE_TAG=li \
      MULE_TP=./results_li/tuned_params_li_v2.json MULE_OUT=_sar${mode}_li python $G/experiments/p4_aml.py full 9 tuned resume >> results_r3/sar_${mode}_li.log 2>&1
  done
  touch results_r3/sar.done ;;
esac
