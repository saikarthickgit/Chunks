#!/usr/bin/env bash
# Full pipeline: tests, A (edge existence), B (speed/memory), C (which bank?), benchmarks,
# communication / chunk experiments (comm, channel, diagnose, rounds), report.
# Finished runs are cached, so re-running only fills in what is missing.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
SEEDS=${SEEDS:-"0 1 2 3 4"}
JOBS=${JOBS:-4}

$PY -m pytest -q tests
$PY -m bidir.edge --neg random hard --seeds $SEEDS --jobs "$JOBS"
$PY -m bidir.speed
$PY -m bidir.wsd --seeds $SEEDS
$PY -m bidir.wsd_hard --seeds $SEEDS --jobs 5
$PY -m bidir.bench acc --jobs 3
$PY -m bidir.bench eff
$PY -m bidir.bench report
$PY -m bidir.comm acc
$PY -m bidir.comm report
$PY -m bidir.longdoc acc
$PY -m bidir.longdoc eff
$PY -m bidir.longdoc report
[ -f results/repair/eff.json ] || $PY -m bidir.repair eff  # timings are not cached per run
$PY -m bidir.repair report
$PY -m bidir.channel acc --threads 4
$PY -m bidir.channel report
$PY -m bidir.diagnose train --threads 4
$PY -m bidir.diagnose probe --threads 4
$PY -m bidir.diagnose report
$PY -m bidir.rounds train --threads 6
$PY -m bidir.rounds trans --threads 6
$PY -m bidir.rounds train --treebank en_gum --L 2 4 --threads 6
$PY -m bidir.rounds train --task edge --L 2 4 --threads 6
$PY -m bidir.rounds train --treebank de_gsd --L 2 4 --threads 5
$PY -m bidir.rounds train --L 2 4 --seeds 3 4 --threads 5
$PY -m bidir.rounds train --enc tf --threads 5
$PY -m bidir.pretrained train --L 2 4 8 16 --seeds 0 1 2 3 4
$PY -m bidir.pretrained train --treebank de_gsd --L 2 4 --threads 1 --gpu-gb 12
$PY -m bidir.pt_checks train
$PY -m bidir.pt_checks report
$PY -m bidir.rounds report
$PY -m bidir.coref train --threads 4
$PY -m bidir.coref train --enc tf --threads 4
$PY -m bidir.coref report
$PY -m bidir.pointer train --threads 6
$PY -m bidir.pointer report
$PY -m bidir.report
