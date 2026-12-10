#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
ABLATION="${1:-}"
CFG_ARGS=(--set "run.seed=$SEED")
TAG="mara"
if [ -n "$ABLATION" ] && [ "$ABLATION" != "mara" ]; then
  CFG_ARGS+=(--config "$ABLATION")
  TAG="$(basename "$ABLATION" .yaml)"
fi
DATA_NAME="avhbench_${TAG}_seed${SEED}"
RUN_NAME="train_avh_${TAG}_seed${SEED}"
"$PY" -m mara.data.build_training --dataset avhbench \
  --run-name "$DATA_NAME" "${CFG_ARGS[@]}"
CUDA_VISIBLE_DEVICES="$GPUS" "$TORCHRUN" --nproc_per_node "$NPROC" \
  -m mara.training.train \
  --train-entries "$MARA_ROOT/outputs/train_data/$DATA_NAME/entries.jsonl" \
  --run-name "$RUN_NAME" "${CFG_ARGS[@]}"
