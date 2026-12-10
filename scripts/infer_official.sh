#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
ADAPTER_OR_RUN="${1:?adapter path or train run-name}"
EVAL_SET="${2:?eval-set}"
RUN_NAME="${3:?run-name}"
PROTOCOL="${4:-}"
if [ -d "$ADAPTER_OR_RUN" ]; then
  ADAPTER="$ADAPTER_OR_RUN"
elif [ -f "$ADAPTER_OR_RUN/adapter_config.json" ]; then
  ADAPTER="$ADAPTER_OR_RUN"
else
  LATEST="$MARA_ROOT/outputs/train/$ADAPTER_OR_RUN/checkpoints/latest.json"
  ADAPTER="$(python -c "import json; print(json.load(open('$LATEST'))['path'])")/adapter"
fi
if [ -z "$PROTOCOL" ]; then
  case "$EVAL_SET" in
    cmm*) PROTOCOL=cmm ;;
    avh*) PROTOCOL=avhbench ;;
    *) PROTOCOL=cmm ;;
  esac
fi
"$PY" -m mara.inference.run_inference \
  --eval-set "$EVAL_SET" --run-name "$RUN_NAME" --adapter "$ADAPTER" \
  --set infer.prompt_style=protocol --set "run.seed=$SEED"
PRED="$MARA_ROOT/outputs/inference/$RUN_NAME/predictions.jsonl"
OUT="$MARA_ROOT/outputs/scores/$RUN_NAME"
"$PY" -m mara.eval.official --predictions "$PRED" --protocol "$PROTOCOL" --out "$OUT"
