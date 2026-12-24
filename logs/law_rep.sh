#!/bin/bash
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate dirrep
set -x
python -m bidir.law train --treebank de_gsd --R 1 2 4 8 --threads 5
python -m bidir.law train --enc tf --L 2 --R 1 2 4 8 --threads 4
python -m bidir.law report > /dev/null
echo CHAIN DONE
