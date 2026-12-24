#!/bin/bash
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate dirrep
set -x
python -m bidir.law train --threads 6
python -m bidir.law report > /dev/null
echo CHAIN DONE
