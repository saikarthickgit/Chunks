#!/bin/bash
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate dirrep
echo "start $(date)"
python -m bidir.tagging train --threads 6 && python -m bidir.tagging report > /dev/null
echo "exit $? $(date)"
