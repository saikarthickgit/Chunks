#!/bin/bash
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate dirrep
set -x
python -m bidir.pointer2 train --threads 3
python -m bidir.pointer2 report > /dev/null
echo CHAIN DONE
