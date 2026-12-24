#!/bin/bash
# E2: pointer seeds 2-4 (30k steps); E6: table-loss configs at 100k steps. Predictions frozen in RESPONSE_TO_REVIEW.md.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate dirrep
export P2_N=16 P2_KMAX=6
( P2_SEEDS=0,1 P2_OUTSUF=_long python -m bidir.pointer2 tablong --threads 3 --steps 100000 > logs/e6_tablong.log 2>&1
  P2_OUTSUF=_long python -m bidir.pointer2 report > /dev/null; echo E6 DONE >> logs/e6_tablong.log ) &
( P2_SEEDS=2,3,4 python -m bidir.pointer2 e2 --threads 3 --steps 30000 > logs/e2_seeds.log 2>&1
  python -m bidir.pointer2 report > /dev/null; echo E2 DONE >> logs/e2_seeds.log ) &
wait
echo CHAIN DONE
