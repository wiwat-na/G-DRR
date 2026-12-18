#!/usr/bin/env bash
# Exploratory E1/E2 (PLAN_exploratory_2026-12-11.md). Small graphs from /home/user/p0rep, Medium from /home/user/v31run.
for n in 25 50 100; do
  (cd /home/user/p0rep && MULE_NLAB=$n MULE_CS=0.01 MULE_DELAYS=0 MULE_NOGATE=1 MULE_DENSITY=1 MULE_D=./data MULE_R=./results_fx \
     MULE_TP=./results/tuned_params_hi_v2.json MULE_OUT=_fx${n}_hi python code/p3_fixed.py full 9 tuned resume >> results_fx/hi_$n.log 2>&1)
  (cd /home/user/p0rep && MULE_NLAB=$n MULE_CS=0.01 MULE_DELAYS=0 MULE_NOGATE=1 MULE_DENSITY=1 MULE_D=./data_li MULE_R=./results_fx MULE_TAG=li \
     MULE_TP=./results_li/tuned_params_li_v2.json MULE_OUT=_fx${n}_li python code/p3_fixed.py full 9 tuned resume >> results_fx/li_$n.log 2>&1)
  for ds in hi li; do
    (cd /home/user/v31run && MULE_NLAB=$n MULE_CS=0.01 MULE_DELAYS=0 MULE_NOGATE=1 MULE_DENSITY=1 MULE_D=./data_${ds}m MULE_R=./results_fx MULE_TAG=${ds}m \
       MULE_TP=./results_v3/tuned_params_hi_${ds}m.json MULE_OUT=_fx${n}_${ds}m python experiments/p3_fixed.py full 9 tuned resume >> results_fx/${ds}m_$n.log 2>&1)
  done
done
touch /home/user/p0rep/results_fx/fixed.done
