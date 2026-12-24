#!/bin/bash
# P0/P1 chain started 2026-11-15: controls first, then float baseline, then seeds 3-4 everywhere
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate dirrep
set -x
python -m bidir.p0 entropy
python -m bidir.p0 train --only _bl _shuf --threads 6
python -m bidir.p0 train --only q0 --threads 6
python -m bidir.rounds train --L 8 16 --seeds 3 4 --threads 6
python -m bidir.rounds train --treebank de_gsd --L 2 4 --seeds 3 4 --threads 6
python -m bidir.rounds train --treebank en_gum --L 2 4 --seeds 3 4 --threads 6
python -m bidir.rounds train --task edge --L 2 4 --seeds 3 4 --threads 6
python -m bidir.rounds train --enc tf --seeds 3 4 --threads 6
echo CHAIN DONE
