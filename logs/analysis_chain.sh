#!/bin/bash
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate dirrep
set -x
python -m bidir.analysis retrain --threads 6
while kill -0 1693695 2>/dev/null; do sleep 30; done
python -m bidir.analysis probe
python -m bidir.analysis report > /dev/null
echo CHAIN DONE
