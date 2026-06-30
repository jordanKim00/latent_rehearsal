#!/usr/bin/env bash
# TESS-2 lm-eval (Dream fork) — full tasks, base (R=0) vs rehearsal (R=4), same harness as
# the Gemma/LLaDA runs. math500 is NOT here (done g1_confirm-style separately per user).
# Runs inside drun_tess2.sh so sdlm deps (diffusers etc.) are present. Idempotent via .done.
set -uo pipefail
cd "$(dirname "$0")/.."
MODEL=/work/models/tess2-v0.1
TASKS=(${TASKS_OVERRIDE:-gsm8k_cot_zeroshot ifeval minerva_math_algebra})
LIMIT="${LIMIT:-}"               # e.g. LIMIT=10 for a smoke test; empty = full
RS="${RS:-0 4}"                  # base then rehearsal
MARK=outputs/dlm/tess2_lmeval; mkdir -p "$MARK"

limflag=""; [ -n "$LIMIT" ] && limflag="--limit $LIMIT"

inner='
set -e
pip install -q diffusers==0.32.2 immutabledict langdetect peft datasets nltk scipy scikit-learn 2>&1 | tail -1
cd /work/external/Dream/eval_instruct
pip install -e ".[math,ifeval]" 2>&1 | tail -1 || true
'
for R in $RS; do
  for task in "${TASKS[@]}"; do
    name="${task}_R${R}${LIMIT:+_lim$LIMIT}"
    if [ -f "$MARK/$name.done" ]; then echo "[lmeval] SKIP $name"; continue; fi
    out="/work/outputs/dlm/tess2_lmeval/$name"
    cmd="$inner
HF_ALLOW_CODE_EVAL=1 PYTHONPATH=. python -m lm_eval --model tess2 \
  --model_args pretrained=$MODEL,rehearse_R=$R,steps=100,gen_length=200,dtype=float32 \
  --tasks $task $limflag --batch_size 1 --num_fewshot 0 \
  --output_path $out --apply_chat_template --confirm_run_unsafe_code --log_samples"
    echo "[lmeval] START $name"
    if scripts/drun_tess2.sh "$cmd"; then
      touch "$MARK/$name.done"; echo "[lmeval] DONE $name"
    else
      echo "[lmeval] FAIL $name"
    fi
  done
done
echo "[lmeval] ALL DONE"
