# LingBot-Video MoE-30B-A3B — Docker (single-GPU inference)

[![build-and-push-image](https://github.com/ethanfel/lingbot-video-docker/actions/workflows/build-image.yml/badge.svg)](https://github.com/ethanfel/lingbot-video-docker/actions/workflows/build-image.yml)
[![ghcr](https://img.shields.io/badge/ghcr.io-ethanfel%2Flingbot--video-blue?logo=docker)](https://github.com/ethanfel/lingbot-video-docker/pkgs/container/lingbot-video)

A self-contained container that runs [`robbyant/lingbot-video-moe-30b-a3b`](https://huggingface.co/robbyant/lingbot-video-moe-30b-a3b)
— an open-source Mixture-of-Experts video-generation model (T2I / T2V / TI2V).
The image bundles the official [`Robbyant/lingbot-video`](https://github.com/Robbyant/lingbot-video)
inference code; **the ~130GB model weights auto-download on first start** into a
mounted volume (not baked into the image).

## What you get

- CUDA 13 base + PyTorch `2.12.1+cu130` (stable pin — see note below).
- The `lingbot_video` diffusers pipeline installed from source.
- A `lingbot` CLI wrapper that mirrors the upstream single-GPU MoE scripts
  (bf16 transformer/text-encoder, fp32 VAE, batched CFG) with sane defaults.
- A **warm-model Gradio web UI** (t2i/t2v/ti2v) on port 7860 — loads the model
  once and keeps it in VRAM.
- Idempotent auto-download via `hf download` (resumes, skips completed files).

## Requirements

- NVIDIA GPU with **lots of VRAM**. The MoE *base* transformer is ~60GB in bf16;
  a 96GB card (e.g. RTX 6000 Pro) runs base T2I/T2V/TI2V comfortably. The
  optional **refiner** is another ~60GB — don't enable it on a single 96GB GPU.
- NVIDIA Container Toolkit working in Docker (on unraid: the **Nvidia-Driver**
  plugin — the same thing that makes the ComfyUI container work).
- **~150GB free disk** on the volume you mount at `/models`.

## Get the image

**Pull the prebuilt image (recommended)** — published to GHCR by GitHub Actions:

```bash
docker pull ghcr.io/ethanfel/lingbot-video:latest
```

**Or build it yourself:**

```bash
docker compose build          # or: docker build -t ghcr.io/ethanfel/lingbot-video:latest .
```

> If your driver needs a newer CUDA base, override it:
> `docker build --build-arg CUDA_TAG=13.3.0-cudnn-runtime-ubuntu24.04 -t ghcr.io/ethanfel/lingbot-video:latest .`

## Run (Web UI — default)

```bash
docker compose up -d          # auto-downloads the model, then serves the web UI
docker compose logs -f        # watch the ~130GB download progress
```

Then open **http://<host>:7860**. Pick a mode (t2v / t2i / ti2v), enter a plain
prompt *or* paste a `prompt.json` caption, set size/duration/steps, and hit
**Generate**. The ~60GB model loads once on the first generation (takes a few
minutes) and stays warm in VRAM for subsequent runs. Outputs also land in
`./work/outputs`.

> **VRAM:** the base pass can peak near ~90GB. The **"Offload text-encoder to
> CPU"** toggle (on by default) encodes the prompt, then **detaches** the ~9GB
> text encoder and parks it on CPU so the denoise loop runs without it. (The VAE
> is left resident — its ~0.5GB isn't worth offloading, and the pipeline's
> restore-before-decode is unreliable.) Detaching, not just `.to("cpu")`, is
> required so diffusers' device detection stays on the GPU. Forced on for the
> 1080p refiner pass.

> **Speed knobs:** **torch.compile transformer** is experimental: the first run
> traces (slow) and changing resolution/duration can re-trigger it; it may not help
> this MoE.
>
> **No Batch CFG / FlashAttention-3.** The DiT's batched-CFG path packs the
> cond+uncond sequences into a var-length batch that calls
> `flash_attn_varlen_func` (FlashAttention-3). FA3 targets Hopper / datacenter
> Blackwell (sm_100), **not** the sm_120 RTX 6000 Pro, so it can't be installed —
> which means batch-CFG is unavailable here and is disabled. The normal path runs
> two sequential CFG passes on PyTorch's native-flash SDPA
> (`DIFFUSERS_ATTN_BACKEND=_native_flash`), which needs no FA3.

> The image-to-video pipeline shares the already-loaded weights, so all three
> modes run without reloading.

### Two-stage refiner (base → high-res)

The UI has a **Two-stage refiner** accordion. Enable it (video modes only) and the
app runs the base pass, then **swaps the ~60GB transformer in place** (base
`transformer/` → `refiner/`) and runs a high-res second pass that re-encodes the
base video, renoises to `t_thresh` (0.85), and denoises a few steps at up to
1080p. Base and refiner **never coexist in VRAM**, so it fits on one 96GB card —
but each switch is a ~60GB disk read (put `/models` on NVMe if you refine often),
and 1080p is where you'll hit VRAM limits first (lower the refiner width/height
if it OOMs). Refined output goes to `./work/outputs/*_refined.mp4`.

## Run (CLI instead)

Set `command: ["idle"]` in `docker-compose.yml` (or pass `idle` as the arg), then:

```bash
docker compose up -d
docker compose logs -f        # wait for READY
```

Once the log says `READY`, generate:

```bash
# Text-to-video (uses a bundled example prompt if you omit --prompt_json/--output)
docker exec -it lingbot-video lingbot t2v

# With your own structured caption + output path (mount it under ./work -> /work)
docker exec -it lingbot-video lingbot t2v \
  --prompt_json /work/prompt.json \
  --output /work/outputs/clip.mp4 \
  --height 480 --width 832 --steps 40 --seed 42

# Text-to-image
docker exec -it lingbot-video lingbot t2i --output /work/outputs/frame.png

# Image-to-video (first frame -> video)
docker exec -it lingbot-video lingbot ti2v \
  --image /work/first_frame.png \
  --prompt_json /work/prompt.json \
  --output /work/outputs/i2v.mp4
```

Outputs land in `./work/outputs` on the host. `lingbot raw <args>` passes
arguments straight to `scripts/inference.py` with no defaults injected; `lingbot
shell` drops you into the repo for full control (e.g. `--run_refiner`).

## Deploying on unraid

**Compose Manager plugin (recommended):** create a new stack, paste
`docker-compose.yml`, and set the two volume host paths to appdata, e.g.:

```yaml
volumes:
  - /mnt/user/appdata/lingbot/models:/models
  - /mnt/user/appdata/lingbot/work:/work
```

**Or the Docker tab → Add Container** (manual template):

| Field | Value |
| --- | --- |
| Repository | `ghcr.io/ethanfel/lingbot-video:latest` |
| Extra Parameters | `--runtime=nvidia` |
| Post Arguments | `ui` (or `idle` for CLI-only) |
| WebUI | `http://[IP]:[PORT:7860]/` |
| Port | `7860` → `7860` |
| Variable | `NVIDIA_VISIBLE_DEVICES=all` |
| Variable | `NVIDIA_DRIVER_CAPABILITIES=compute,utility,video` |
| Variable | `AUTO_DOWNLOAD=1` |
| Path | `/models` → `/mnt/user/appdata/lingbot/models` |
| Path | `/work` → `/mnt/user/appdata/lingbot/work` |

With `ui`, unraid shows a **WebUI** button that opens the Gradio app on port
7860. With `idle`, run generations from the unraid **console** (the container's
`>_` icon) or `docker exec`, exactly as above.

## Prompts: the structured-caption format

The DiT consumes **structured JSON captions**, not casual prompts. Ready-made
examples ship inside the image at `assets/cases/{t2i,t2v,ti2v}/example_*/prompt.json`
(and are used automatically if you omit `--prompt_json`). To write your own,
copy an example and edit the fields — the important one is
`caption.comprehensive_description` (plus per-element `actions` with timestamps
for video). Shape:

```json
{
  "caption": {
    "comprehensive_description": { "scene_content_description": "...", "camera_movement_description": "..." },
    "camera_info": { "color": "Warm", "frame_size": "Medium", "lighting": "Soft light" },
    "prominent_elements": [
      { "name": "young woman", "description": "...",
        "actions": [ { "timestamp": "[0.0s - 0.5s]", "action": "stands still, smiling" } ] }
    ]
  }
}
```

To turn plain-English prompts into this format automatically you'd add the
optional **prompt rewriter** (Qwen3.6-27B + LoRA, ~54GB). It's not included in
this build to keep it lean; see the upstream repo's `rewriter/` if you want it.

## Configuration (env vars)

| Var | Default | Purpose |
| --- | --- | --- |
| `AUTO_DOWNLOAD` | `1` | Download the model on start; `0` to skip |
| `FORCE_DOWNLOAD` | `0` | `1` re-verifies/re-downloads even if present |
| `MODEL_REPO` | `robbyant/lingbot-video-moe-30b-a3b` | HF repo to pull |
| `MODEL_DIR` | `/models/lingbot-video-moe-30b-a3b` | Where weights live |
| `HF_TOKEN` | *(empty)* | Only for gated/private repos |
| `HEIGHT` / `WIDTH` | `480` / `832` | Default size when not passed to `lingbot` |
| `BACKEND` | `diffusers` | `diffusers` (or `sglang` if you add it) |

Pre-seed weights without starting a generation:
`docker exec -it lingbot-video lingbot download`.

## Note on the PyTorch pin

Upstream `requirements.txt` pins a **nightly** (`torch==2.12.0.dev20260220+cu130`)
that PyTorch's index no longer hosts — nightlies are pruned daily, so building
against it fails. This image pins the matching **stable** release
`torch==2.12.1+cu130` / `torchvision==0.27.1+cu130` (same 2.12 series). Override
via `--build-arg TORCH_VERSION=... --build-arg TORCHVISION_VERSION=...` if needed.
