#!/usr/bin/env bash
# Selective Calibrated Opening (SCO) sweep on math500_numeric (per user: "math500으로 테스트").
# math500 is our core POSITIVE task (self-pipe +4pp) with enough breaks → ideal to test whether
# cold-anchored residual (alpha) + entropy-preserving temperature (tau) KEEP fixes while CUTTING
# breaks. alpha=1,tau=1 == raw warm-start (baseline). Reports fix/break/net per config.
set -uo pipefail
cd "$(dirname "$0")/.."
MARK=outputs/dlm/sco; mkdir -p "$MARK"
log(){ echo "[sco $(date +%H:%M:%S)] $*"; }
DS=math500_numeric
N="${N:-100}"
R="${R:-4}"

wait_gpus_free(){
  while true; do
    busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000{c++} END{print c+0}')
    [ "$busy" -eq 0 ] && return; sleep 30
  done
}
run(){  # alpha tau gateflag
  local a="$1" t="$2" g="$3"
  local name="${DS}_R${R}_a${a}_t${t}${g:+_g}"
  [ -f "$MARK/$name.done" ] && { log "SKIP $name"; return; }
  wait_gpus_free; log "START a=$a t=$t gate=${g:-0}"
  if scripts/drun_dlm.sh python scripts/calibrated_opening.py \
       --dataset "$DS" --n "$N" --R "$R" --alpha "$a" --tau "$t" $g; then
    touch "$MARK/$name.done"; log "DONE $name"
  else log "FAIL $name"; fi
}

# baseline = raw warm-start
run 1.0 1.0 ""
# alpha sweep (tau=1): residual scale
run 0.75 1.0 ""
run 0.5  1.0 ""
run 0.25 1.0 ""
# temperature sweep (alpha=0.5): entropy-preserving opening
run 0.5  1.5 ""
run 0.5  2.0 ""
# base-confidence gate (alpha=0.5, tau=1.5)
run 0.5  1.5 "--base_gate"

log "ALL SCO DONE"
