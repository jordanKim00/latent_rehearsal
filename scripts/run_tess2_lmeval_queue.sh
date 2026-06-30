#!/usr/bin/env bash
# TESS-2 lm-eval queue (runs after the currently-running math500 frees the GPUs).
# Per user: full tasks via the Dream lm-eval adapter. Waits for GPUs, then smoke→full.
set -uo pipefail
cd "$(dirname "$0")/.."
MARK=outputs/dlm/queue_markers; mkdir -p "$MARK" outputs/dlm
log(){ echo "[lmq $(date +%H:%M:%S)] $*"; }

wait_gpus_free(){
  log "waiting for GPUs to free (current math500 etc.)..."
  while true; do
    busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000{c++} END{print c+0}')
    [ "$busy" -eq 0 ] && { log "GPUs free"; return; }
    sleep 30
  done
}
run_job(){
  local name="$1"; shift
  [ -f "$MARK/$name.done" ] && { log "SKIP $name"; return; }
  wait_gpus_free; log "START $name"
  if "$@"; then touch "$MARK/$name.done"; log "DONE $name"; else log "FAIL $name"; fi
}

# 1) smoke (gsm8k limit 5, base+R4) — verify the tess2 adapter runs under lm-eval
run_job tess2_lmeval_smoke \
  env LIMIT=5 TASKS_OVERRIDE=gsm8k_cot_zeroshot RS="0 4" bash scripts/lmeval_tess2.sh

# 2) full (gsm8k_cot_zeroshot, ifeval, minerva_math_algebra), base vs R=4
run_job tess2_lmeval_full \
  env TASKS_OVERRIDE="gsm8k_cot_zeroshot ifeval minerva_math_algebra" RS="0 4" bash scripts/lmeval_tess2.sh

log "ALL LMEVAL DONE"
