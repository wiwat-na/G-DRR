#!/usr/bin/env bash
# ROUND 3 addendum F1 (audit M15): Elliptic with local features only, LightGBM, d = 0, seeds 0-8, gates as in v3.1.
cd /home/user/p0rep; mkdir -p results_r3
MULE_DELAYS=0 MULE_NSEED=9 python /home/user/G-DRR/experiments/p4_elliptic_local.py /home/user/data/elliptic/elliptic_bitcoin_dataset \
  /home/user/G-DRR/experiments results_r3/gatecmp_local_elliptic.csv resume >> results_r3/local_elliptic.log 2>&1
touch results_r3/local.done
