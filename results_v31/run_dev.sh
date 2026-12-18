#!/usr/bin/env bash
# PROTOCOL_v3.1 development runs: d = 0, seeds 0-8, on the four development datasets (used to build the condition model)
cd /home/user/p0rep
G=/home/user/p0rep/results; GL=/home/user/p0rep/results_li
MULE_DELAYS=0 MULE_DENSITY=1 MULE_D=./data MULE_R=./results_v31 MULE_TP=$G/tuned_params_hi_v2.json MULE_OUT=_v31_hi python code/p3_gate.py full 9 tuned resume > results_v31/hi.log 2>&1
MULE_DELAYS=0 MULE_DENSITY=1 MULE_D=./data_li MULE_R=./results_v31 MULE_TAG=li MULE_TP=$GL/tuned_params_li_v2.json MULE_OUT=_v31_li python code/p3_gate.py full 9 tuned resume > results_v31/li.log 2>&1
MULE_DELAYS=0 MULE_DENSITY=1 MULE_R=./results_v31 MULE_TP=$G/tuned_params_paysim_v2.json MULE_OUT=_v31 python code/p3_paysim.py nobal 9 tuned resume > results_v31/paysim.log 2>&1
MULE_DELAYS=0 MULE_NSEED=9 python code/p3_elliptic.py /home/user/data/elliptic/elliptic_bitcoin_dataset /home/user/p0rep/code results_v31/gatecmp_v31_elliptic.csv resume > results_v31/elliptic.log 2>&1
touch results_v31/dev.done
