#!/usr/bin/env bash
# Docker launcher for DiffusionGemma latent-rehearsal experiments.
#
# The repository is mounted at /work. Put local model weights under ./models/
# so they are visible inside the container, e.g.
#   models/diffusiongemma-26B-A4B-it
#
# Example:
#   scripts/drun_dlm.sh python scripts/g1_confirm.py --dataset math500 --n 500 --R 4
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
exec docker run --rm --gpus all \
  --shm-size=32g --ipc=host \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HUB_ENABLE_HF_TRANSFER=1 \
  -e HF_HOME=/home/moe/.cache/huggingface \
  -e PYTHONUNBUFFERED=1 \
  -v "$REPO":/work -w /work \
  -v docker_hf-cache:/home/moe/.cache/huggingface \
  moe-dlm:latest "$@"
