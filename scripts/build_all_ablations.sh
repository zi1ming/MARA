#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
DS="${1:?dataset avhbench|cmm}"
for abl in mara benchmark_format_only no_trace no_grounded no_pref; do
  if [ "$abl" = "mara" ]; then
    "$PY" -m mara.data.build_training --dataset "$DS" \
      --run-name "${DS}_${abl}_seed${SEED}" --set "run.seed=$SEED"
  else
    "$PY" -m mara.data.build_training --dataset "$DS" \
      --config "configs/ablations/${abl}.yaml" \
      --run-name "${DS}_${abl}_seed${SEED}" --set "run.seed=$SEED"
  fi
done
