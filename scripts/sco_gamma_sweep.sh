#!/usr/bin/env bash
# Temporal residual-EMA (gamma) sweep on math500_numeric FULL (318) — the proper-power test.
#   m_r = gamma*m_{r-1} + (1-gamma)*(l_r - c) ;  open = c + alpha*m_R   (alpha=0.75 fixed)
# gamma is the temporal-consensus knob (the axis alpha couldn't move). gamma=0 == raw last-step
# SCO baseline. Full 318 so fix/break (15-25) beat the ±3 Poisson noise that plagued n=100.
# Hypothesis (user): gamma~0.25-0.5 best; gamma>=0.75 too sluggish.
set -uo pipefail
cd "$(dirname "$0")/.."
MARK=outputs/dlm/sco; mkdir -p "$MARK"
log(){ echo "[gamma $(date +%H:%M:%S)] $*"; }
DS="${DS:-math500}"; N="${N:-100000}"; R="${R:-4}"; ALPHA="${ALPHA:-0.75}"; TAU="${TAU:-1.0}"

wait_gpus_free(){ while true; do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000{c++} END{print c+0}')
  [ "$busy" -eq 0 ] && return; sleep 30; done; }

run(){  # gamma
  local g="$1"
  local name="${DS}_R${R}_a${ALPHA}_t${TAU}_g${g}"
  # skip if the RESULT json already exists (permission-safe; .done files can be root-owned)
  [ -f "$MARK/$name.json" ] && { log "SKIP $name (json exists)"; return; }
  wait_gpus_free; log "START gamma=$g (alpha=$ALPHA tau=$TAU, full)"
  if scripts/drun_dlm.sh python scripts/calibrated_opening.py \
       --dataset "$DS" --n "$N" --R "$R" --alpha "$ALPHA" --tau "$TAU" --gamma "$g"; then
    log "DONE $name"   # result json is the marker (idempotent skip above)
  else log "FAIL $name"; fi
}

run 0.0    # raw last-step (baseline)
run 0.25
run 0.5
run 0.75
log "ALL GAMMA DONE"
