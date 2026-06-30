#!/usr/bin/env bash
# TESS-2 launcher: moe-dlm container + sdlm runtime deps installed at startup.
# sdlm needs diffusers/peft/etc; the moe-dlm image (transformers 5.12) lacks them, and
# --rm means we install per run. diffusers 0.32.2 imports FLAX_WEIGHTS_NAME (gone in tf
# 5.12) — tess2_gen.py shims that at import time. Deps install is ~30-60s, cached layers
# in the HF volume don't persist pip, so we reinstall (quiet) each run.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
exec docker run --rm --gpus all \
  --shm-size=32g --ipc=host \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HOME=/home/moe/.cache/huggingface \
  -e PYTHONUNBUFFERED=1 \
  -v "$REPO":/work -w /work \
  -v docker_hf-cache:/home/moe/.cache/huggingface \
  moe-dlm:latest bash -c "
    pip install -q diffusers==0.32.2 immutabledict langdetect peft datasets nltk scipy scikit-learn 2>&1 | tail -1
    $*
  "
