#!/usr/bin/env bash
# UNATTENDED full benchmark sweep: DiffusionGemma base (R=0) vs rehearsal (R=4) across
# all benchmarks via lm-eval. Each (task, R) is independent; a failure skips to the next
# so the whole sweep survives. Results land in outputs/dlm/lmeval/<task>_R<R>/.
# Run on host: bash scripts/auto_lmeval_gemma.sh   (it drives the moe-dlm container)
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/dlm/lmeval
STATUS=outputs/dlm/lmeval/STATUS.txt
: > "$STATUS"
MODEL=/work/models/diffusiongemma-26B-A4B-it

# task : max_new_tokens : limit   (BONGAME = FULL: limit 0 = entire test set)
# task names verified against the installed lm_eval registry.
# DIVERSITY-FIRST order: one of each category early (so even if 48h runs short we have
# base-vs-R4 on math / reasoning / MC / instruction / code), THEN the rest of minerva.
# NOTE: gpqa_* removed — gated dataset (Idavidrein/gpqa needs HF auth, unavailable
# unattended). Challenging reasoning is covered by minerva precalc/intermediate (hard
# math) + mmlu_generative. Code tasks need HF_ALLOW_CODE_EVAL=1 (added in run()).
TASKS=(
  "minerva_math_algebra:512:0"          # math (done)
  "gsm8k_cot_zeroshot:512:0"            # grade-school math (done)
  "humaneval:512:0"                     # code (retry w/ HF_ALLOW_CODE_EVAL)
  "ifeval:512:0"                        # instruction following
  # mmlu_flan_n_shot_generative REMOVED — it's a 57-subject GROUP (14042 docs) and
  # --limit applies per-subject, so it can't be capped and would eat the whole 48h.
  # Broad-knowledge MC isn't our strength anyway; prioritise the math reasoning where
  # rehearsal helps most (+4pp). The remaining minerva subjects (FULL) come next.
  "minerva_math_intermediate_algebra:512:0"  # hard math reasoning
  "minerva_math_precalc:512:0"               # hard math reasoning
  "minerva_math_prealgebra:512:0"
  "minerva_math_num_theory:512:0"
  "minerva_math_counting_and_prob:512:0"
  "minerva_math_geometry:512:0"
  "mbpp:512:0"                          # code #2 (likely base=0 like humaneval, last)
)

run () {
  local task="$1" mnt="$2" lim="$3" R="$4"
  local out="/work/outputs/dlm/lmeval/${task}_R${R}"
  local log="outputs/dlm/lmeval/${task}_R${R}.log"
  local done="outputs/dlm/lmeval/${task}_R${R}.done"
  local limflag=""; [ "$lim" != "0" ] && limflag="--limit $lim"
  # IDEMPOTENT: skip if already completed (so a restart resumes, never repeats)
  if [ -f "$done" ]; then
    echo "[lmeval] SKIP (done)  $task R=$R" | tee -a "$STATUS"; return 0
  fi
  echo "[lmeval] $(date +%H:%M:%S) START $task R=$R (limit=$lim)" | tee -a "$STATUS"
  # per-task timeout (6h) so a hung task can never freeze the whole 48h sweep
  timeout 21600 scripts/drun_dlm.sh bash -c "
    cd /work/external/Dream/eval_instruct
    pip install -e '.[math,ifeval]' -q 2>/dev/null
    git config --global --add safe.directory /work/external/Dream 2>/dev/null
    export HF_ALLOW_CODE_EVAL=1   # required by humaneval/mbpp code-execution scoring
    PYTHONPATH=. python -m lm_eval --model diffgemma \
      --model_args pretrained=$MODEL,rehearse_R=$R,max_new_tokens=$mnt,max_denoising_steps=48 \
      --tasks $task $limflag --batch_size 1 --num_fewshot 0 \
      --output_path $out --apply_chat_template --confirm_run_unsafe_code --log_samples
  " > "$log" 2>&1
  if grep -qE "\|Tasks\||exact_match|math_verify|acc |pass@1|prompt_level" "$log"; then
    echo "[lmeval] DONE  $task R=$R" | tee -a "$STATUS"
    grep -E "\|.*\|.*[0-9]\.[0-9]" "$log" | tail -8 | tee -a "$STATUS"
    touch "$done"
  else
    echo "[lmeval] FAIL  $task R=$R (skipping; will retry on next sweep pass)" | tee -a "$STATUS"
    grep -E "Error|Traceback|NotImplemented|raise" "$log" | tail -3 | tee -a "$STATUS"
  fi
}

for entry in "${TASKS[@]}"; do
  IFS=":" read -r task mnt lim <<< "$entry"
  run "$task" "$mnt" "$lim" 0     # base
  run "$task" "$mnt" "$lim" 4     # rehearsal
done
echo "[lmeval] ALL DONE $(date +%H:%M:%S)" | tee -a "$STATUS"
