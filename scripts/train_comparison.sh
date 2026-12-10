#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
METHOD="${1:?omnidpo|moddpo}"
DATASET="${2:?avhbench|cmm}"
RUN_NAME="${3:-${METHOD}_${DATASET}_seed${SEED}}"
CUDA_VISIBLE_DEVICES="$GPUS" "$TORCHRUN" --nproc_per_node "$NPROC" \
  -m mara.training.comparisons \
  --method "$METHOD" --dataset "$DATASET" --run-name "$RUN_NAME" \
  --set "run.seed=$SEED"
