#!/usr/bin/env bash
# Gemma IFBench (OOD instruction-following, allenai) — base R=0 vs rehearsal R=4, full 300.
# IFBench = same schema as IFEval, 58 NEW verifiable constraints (harder, OOD). Logs tpf
# (real decode cost) via the patched diffgemma adapter. Reuses ifeval_breakdown.py-style
# analysis later. Runs in moe-dlm; waits for free GPUs; idempotent via .done markers.
set -uo pipefail
cd "$(dirname "$0")/.."
MODEL=/work/models/diffusiongemma-26B-A4B-it
MARK=outputs/dlm/gemma_ifbench; mkdir -p "$MARK"
log(){ echo "[ifbsweep $(date +%H:%M:%S)] $*"; }

wait_gpus_free(){
  log "waiting for GPUs..."
  while true; do
    busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000{c++} END{print c+0}')
    [ "$busy" -eq 0 ] && { log "GPUs free"; return; }
    sleep 30
  done
}
run_one(){  # name R
  local name="$1" R="$2"
  [ -f "$MARK/$name.done" ] && { log "SKIP $name"; return; }
  wait_gpus_free; log "START $name (R=$R)"
  out="/work/outputs/dlm/gemma_ifbench/$name"
  cmd="cd /work/external/Dream/eval_instruct && \
    pip install -q -e '.[ifeval]' emoji syllapy datasets 2>&1 | tail -1 ; \
    HF_ALLOW_CODE_EVAL=1 PYTHONPATH=. python -m lm_eval --model diffgemma \
    --model_args pretrained=$MODEL,rehearse_R=$R,max_new_tokens=512,max_denoising_steps=48,t_max=0.8,t_min=0.4 \
    --tasks ifbench --batch_size 1 --num_fewshot 0 \
    --output_path $out --apply_chat_template --log_samples"
  if scripts/drun_dlm.sh bash -c "$cmd"; then
    touch "$MARK/$name.done"; log "DONE $name"
  else log "FAIL $name"; fi
}

run_one ifbench_R0 0
run_one ifbench_R4 4
log "ALL IFBENCH DONE"
