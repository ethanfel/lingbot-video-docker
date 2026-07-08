# syntax=docker/dockerfile:1.7
#
# LingBot-Video MoE-30B-A3B — single-GPU inference container
# Target: NVIDIA GPU with plenty of VRAM (base MoE transformer is ~60GB bf16;
#         96GB cards like the RTX 6000 Pro run base t2i/t2v/ti2v comfortably).
#
# The upstream requirements.txt pins a PyTorch *nightly* (2.12.0.dev20260220+cu130)
# that PyTorch's index no longer hosts (nightlies are garbage-collected daily).
# We pin the matching *stable* cu130 release instead — same 2.12 series, reproducible.

ARG CUDA_TAG=13.0.3-cudnn-runtime-ubuntu24.04
FROM nvidia/cuda:${CUDA_TAG}

# ---- versions (override at build time with --build-arg) ----------------------
ARG TORCH_VERSION=2.12.1
ARG TORCHVISION_VERSION=0.27.1
ARG CU_TAG=cu130
ARG LINGBOT_REF=master

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# ---- system deps -------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-pip \
        git ca-certificates curl tini \
        ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# ---- isolated venv (ubuntu 24.04 pip is PEP-668 externally-managed) -----------
ENV VIRTUAL_ENV=/opt/venv
RUN python3 -m venv "$VIRTUAL_ENV"
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
RUN pip install --upgrade pip setuptools wheel

# ---- PyTorch (CUDA 13.0 stable wheels) ---------------------------------------
RUN pip install --index-url https://download.pytorch.org/whl/${CU_TAG} \
        "torch==${TORCH_VERSION}+${CU_TAG}" \
        "torchvision==${TORCHVISION_VERSION}+${CU_TAG}"

# ---- LingBot-Video source + python deps --------------------------------------
RUN git clone --depth 1 --branch "${LINGBOT_REF}" \
        https://github.com/Robbyant/lingbot-video /opt/lingbot-video
WORKDIR /opt/lingbot-video

# Install the repo's pinned deps EXCEPT torch/torchvision + the nightly index
# line (handled above). transformers/diffusers/peft pins are kept as-is.
RUN grep -vE '^(--extra-index-url|torch==|torchvision==)' requirements.txt > /tmp/req.txt \
    && pip install -r /tmp/req.txt \
    && pip install -e . --no-deps \
    && pip install "huggingface_hub[hf_xet]>=0.35" "gradio>=5,<6"

# ---- C toolchain for torch.compile / triton (runtime kernel builds) ----------
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential python3-dev \
    && rm -rf /var/lib/apt/lists/*

# ---- helper scripts + web UI -------------------------------------------------
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
COPY docker/lingbot       /usr/local/bin/lingbot
COPY docker/app.py        /opt/ui/app.py
RUN chmod +x /usr/local/bin/entrypoint.sh /usr/local/bin/lingbot

# ---- runtime defaults --------------------------------------------------------
ENV MODELS_DIR=/models \
    MODEL_REPO=robbyant/lingbot-video-moe-30b-a3b \
    MODEL_DIR=/models/lingbot-video-moe-30b-a3b \
    OUTPUT_DIR=/work/outputs \
    HF_HOME=/models/.hf \
    HF_XET_HIGH_PERFORMANCE=1 \
    AUTO_DOWNLOAD=1 \
    BACKEND=diffusers \
    HEIGHT=480 WIDTH=832 \
    PYTHONPATH=/opt/lingbot-video:/opt/lingbot-video/rewriter \
    DIFFUSERS_ATTN_BACKEND=_native_flash \
    LINGBOT_MOE_PAD_BACKEND=vectorized \
    LINGBOT_MOE_EXPERT_BACKEND=grouped_mm \
    LINGBOT_QWEN_ATTN_IMPLEMENTATION=sdpa \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video

EXPOSE 7860
VOLUME ["/models", "/work"]

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
CMD ["idle"]
