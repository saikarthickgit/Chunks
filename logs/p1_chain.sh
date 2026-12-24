#!/bin/bash
# 2026-11-16: resume of p0_chain.sh after it died at de_gsd seed 3 (cached runs skipped)
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate dirrep
set -x
python -m bidir.rounds train --treebank de_gsd --L 2 4 --seeds 3 4 --threads 6
python -m bidir.rounds train --treebank en_gum --L 2 4 --seeds 3 4 --threads 6
python -m bidir.rounds train --task edge --L 2 4 --seeds 3 4 --threads 6
python -m bidir.rounds train --enc tf --seeds 3 4 --threads 6
echo CHAIN DONE
