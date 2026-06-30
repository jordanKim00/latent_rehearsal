set -e
cd /work/external/Dream/eval_instruct
pip install -q -e ".[ifeval]" 2>&1 | tail -1
for R in 0 4; do
  HF_ALLOW_CODE_EVAL=1 PYTHONPATH=. python -m lm_eval --model diffgemma \
    --model_args pretrained=/work/models/diffusiongemma-26B-A4B-it,rehearse_R=$R,max_new_tokens=512,max_denoising_steps=48,t_max=0.8,t_min=0.4 \
    --tasks ifeval --batch_size 1 --num_fewshot 0 \
    --output_path /work/outputs/dlm/ifeval_tpf/R$R --apply_chat_template --log_samples
done
