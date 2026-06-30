# MoE Diffusion-LM (DiffusionGemma) environment.
# DiffusionGemma (google/diffusiongemma-26B-A4B-it) requires transformers >= 5.8
# (DiffusionGemmaForBlockDiffusion / model_type "diffusion_gemma"), which the old
# moe-p:latest image (transformers 4.45.2) cannot load. This image targets that
# new base model only; it does not touch the abandoned MoE-P / latent-fusion stack.
#
# Base CUDA must be <= host driver 535.183.01 (max CUDA 12.2). A cuda12.4 base
# triggers "Error 804: forward compatibility ... non supported HW" and falls back
# to CPU. pytorch 2.6.0 ships only cu118 and cu124 tags, so we use the cu118
# build (verified torch.cuda.is_available()==True with 4x RTX 3090 on this host).
FROM pytorch/pytorch:2.6.0-cuda11.8-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    PIP_NO_CACHE_DIR=1

# git is needed in case we want an editable/main install later; the rest are
# light runtime conveniences.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Pin to the first stable line that ships diffusion_gemma. 5.12.1 is the current
# stable on PyPI and is >= the 5.8.0.dev0 the checkpoint was exported with.
RUN pip install --upgrade pip && \
    pip install \
        "transformers==5.12.1" \
        "accelerate>=1.0.0" \
        "safetensors>=0.4.5" \
        "sentencepiece>=0.2.0" \
        "hf_transfer>=0.1.8" \
        "pillow>=10.0.0" \
        "numpy<2.3"

WORKDIR /work
CMD ["/bin/bash"]
