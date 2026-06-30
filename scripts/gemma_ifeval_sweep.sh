#!/usr/bin/env bash
# Gemma DiffusionGemma IFEval sweep to TEST the global-structure hypothesis:
#   - R-sweep: rehearse_R = 0,2,4,8  (warm-start iterations)         [primary]
#   - step-sweep: max_denoising_steps = 24,48  at fixed R            [secondary]
# Each run saves --log_samples so ifeval_breakdown.py can decompose Δ by #constraints,
# composition type, and output length. Runs in the moe-dlm container (diffgemma adapter).
# Waits for GPUs to free first (TESS-2 may still be running). Idempotent via .done markers.
set -uo pipefail
cd "$(dirname "$0")/.."
MODEL=/work/models/diffusiongemma-26B-A4B-it
MARK=outputs/dlm/gemma_ifeval; mkdir -p "$MARK"
log(){ echo "[gifsweep $(date +%H:%M:%S)] $*"; }

wait_gpus_free(){
  log "waiting for GPUs to free (TESS-2 etc.)..."
  while true; do
    busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000{c++} END{print c+0}')
    [ "$busy" -eq 0 ] && { log "GPUs free"; return; }
    sleep 30
  done
}

run_one(){  # name R steps
  local name="$1" R="$2" steps="$3"
  [ -f "$MARK/$name.done" ] && { log "SKIP $name"; return; }
  wait_gpus_free; log "START $name (R=$R steps=$steps)"
  out="/work/outputs/dlm/gemma_ifeval/$name"
  cmd="cd /work/external/Dream/eval_instruct && \
    pip install -q -e '.[ifeval]' 2>&1 | tail -1 ; \
    PYTHONPATH=. python -m lm_eval --model diffgemma \
    --model_args pretrained=$MODEL,rehearse_R=$R,max_new_tokens=512,max_denoising_steps=$steps,t_max=0.8,t_min=0.4 \
    --tasks ifeval --batch_size 1 --num_fewshot 0 \
    --output_path $out --apply_chat_template --log_samples"
  if scripts/drun_dlm.sh bash -c "$cmd"; then
    touch "$MARK/$name.done"; log "DONE $name"
  else log "FAIL $name"; fi
}

# R-sweep at default steps=48 (primary: warm-start iteration R)
run_one ifeval_R0_s48 0 48
run_one ifeval_R2_s48 2 48
run_one ifeval_R4_s48 4 48
run_one ifeval_R8_s48 8 48

# step-sweep at R=4 (secondary: outer diffusion steps; R0_s48 above is the matched base)
run_one ifeval_R4_s24 4 24
run_one ifeval_R0_s24 0 24

log "ALL GEMMA IFEVAL SWEEP DONE"
