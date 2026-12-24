#!/bin/bash
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate dirrep
export P2_N=16 P2_KMAX=6
set -x
python -m bidir.pointer2 train --threads 4 --steps 30000
python -m bidir.pointer2 report > /dev/null
echo CHAIN DONE
