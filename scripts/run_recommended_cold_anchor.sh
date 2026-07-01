#!/usr/bin/env bash
# One-command entrypoint for the strongest current cold-anchored opening preset.
#
# Default preset, from full MATH-500 calibration:
#   R=4, alpha=0.75, tau=1.0, gamma=0.0
#
set -euo pipefail
cd "$(dirname "$0")/.."

DS="${DS:-math500}"
N="${N:-500}"
R="4"
ALPHA="0.75"
TAU="1.0"
GAMMA="0.0"
SEED="${SEED:-42}"
OUT="${OUT:-outputs/dlm/sco/${DS}_recommended_R${R}_a${ALPHA}_t${TAU}_g${GAMMA}.json}"

extra=()
if [ "${BASE_GATE:-0}" = "1" ]; then
  extra+=(--base_gate)
fi

echo "[recommended-cold-anchor]"
echo "  dataset=$DS n=$N seed=$SEED"
echo "  R=$R alpha=$ALPHA tau=$TAU gamma=$GAMMA base_gate=${BASE_GATE:-0}"
echo "  out=$OUT"

exec scripts/drun_dlm.sh python scripts/calibrated_opening.py \
  --dataset "$DS" \
  --n "$N" \
  --R "$R" \
  --alpha "$ALPHA" \
  --tau "$TAU" \
  --gamma "$GAMMA" \
  --seed "$SEED" \
  --out "$OUT" \
  "${extra[@]}"
