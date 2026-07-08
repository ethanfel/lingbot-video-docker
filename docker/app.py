"""Minimal warm-model Gradio UI for LingBot-Video MoE-30B-A3B.

Loads the diffusers pipeline ONCE (kept in VRAM) and serves t2i / t2v / ti2v
requests by reusing the repo's own tested helpers (lingbot_video.runner). The
image-to-video pipeline shares the already-loaded modules, so it costs no extra
VRAM.

Env: MODEL_DIR, OUTPUT_DIR, GRADIO_SERVER_NAME, GRADIO_SERVER_PORT.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import torch
import gradio as gr

from lingbot_video import runner
from lingbot_video.utils import caption_from_sample, num_frames_from_duration
from lingbot_video.pipeline_lingbot_video import (
    DEFAULT_NEGATIVE_PROMPT,
    DEFAULT_NEGATIVE_PROMPT_IMAGE,
)
from lingbot_video.pipeline_lingbot_video_i2v import LingBotVideoImageToVideoPipeline

MODEL_DIR = os.environ.get("MODEL_DIR", "/models/lingbot-video-moe-30b-a3b")
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/work/outputs"))
DTYPE_MAP = {
    "default": torch.bfloat16,
    "transformer": torch.bfloat16,
    "text_encoder": torch.bfloat16,
    "vae": torch.float32,
}

_state: dict[str, object] = {"base": None, "i2v": None}
_lock = threading.Lock()


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _ensure_base():
    """Load the base pipeline once (serves t2i + t2v); cache it."""
    if _state["base"] is not None:
        return _state["base"]
    with _lock:
        if _state["base"] is None:
            if not (Path(MODEL_DIR) / "model_index.json").exists():
                raise gr.Error(
                    f"No model at {MODEL_DIR}. Wait for the container's auto-download "
                    "to finish, or run `lingbot download`."
                )
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
            _state["base"] = runner._load_diffusers_pipe(
                Path(MODEL_DIR), DTYPE_MAP, mode="t2v", transformer_subfolder="transformer"
            )
    return _state["base"]


def _ensure_i2v():
    """Build the image-to-video pipeline from the base pipe's modules (shared weights)."""
    base = _ensure_base()
    if _state["i2v"] is not None:
        return _state["i2v"]
    with _lock:
        if _state["i2v"] is None:
            i2v = LingBotVideoImageToVideoPipeline(
                transformer=base.transformer,
                vae=base.vae,
                text_encoder=base.text_encoder,
                processor=base.processor,
                scheduler=base.scheduler,
            )
            _state["i2v"] = i2v.to(_device())
    return _state["i2v"]


def _resolve_prompt(text: str) -> str:
    """Accept either a plain caption or a structured JSON caption (like prompt.json)."""
    text = (text or "").strip()
    if not text:
        raise gr.Error("Enter a prompt or paste a JSON caption.")
    if text[0] in "[{":
        try:
            data = json.loads(text)
            if isinstance(data, list) and data:
                data = data[0]
            if isinstance(data, dict):
                return caption_from_sample(data)
        except json.JSONDecodeError:
            pass  # not JSON -> treat as a plain prompt
    return text


def generate(
    mode, prompt_text, image, height, width, duration, fps,
    steps, guidance, shift, seed, negative, batch_cfg,
    progress=gr.Progress(track_tqdm=False),
):
    progress(0.0, desc="Loading model (first run loads ~60GB, can take minutes)…")
    prompt = _resolve_prompt(prompt_text)
    neg = (negative or "").strip() or (
        DEFAULT_NEGATIVE_PROMPT_IMAGE if mode == "t2i" else DEFAULT_NEGATIVE_PROMPT
    )
    height, width = int(height), int(width)

    if mode == "t2i":
        num_frames = 1
    else:
        num_frames = num_frames_from_duration(float(duration), int(fps))

    generator = torch.Generator(device=_device()).manual_seed(int(seed))
    call = dict(
        prompt=prompt,
        negative_prompt=neg,
        height=height,
        width=width,
        num_frames=num_frames,
        num_inference_steps=int(steps),
        guidance_scale=float(guidance),
        shift=float(shift),
        generator=generator,
        output_type="np",
        batch_cfg=bool(batch_cfg),
    )

    if mode == "ti2v":
        pipe = _ensure_i2v()
        img = image if image is not None else runner._make_default_image(height, width)
        call["image"] = img.convert("RGB")
    else:
        pipe = _ensure_base()

    progress(0.35, desc=f"Generating ({mode}, {num_frames} frame(s), {steps} steps)…")
    with torch.no_grad():
        result = pipe(**call)
    frames = runner._extract_frames(result)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{mode}_{int(time.time())}_{int(seed)}"
    if mode == "t2i":
        out = OUTPUT_DIR / f"{stem}.png"
        runner._save_frames(frames, mode, out, int(fps))
        return str(out), None
    out = OUTPUT_DIR / f"{stem}.mp4"
    runner._save_frames(frames, mode, out, int(fps))
    return None, str(out)


def _toggle_image(mode):
    return gr.update(visible=(mode == "ti2v"))


with gr.Blocks(title="LingBot-Video MoE-30B-A3B") as demo:
    gr.Markdown(
        "# LingBot-Video · MoE-30B-A3B\n"
        "Warm-loaded video generation (T2I / T2V / TI2V). The model loads once on the "
        "first generation and stays in VRAM. Prompts can be plain text **or** a structured "
        "JSON caption (paste the contents of a `prompt.json`)."
    )
    with gr.Row():
        with gr.Column(scale=3):
            mode = gr.Radio(["t2v", "t2i", "ti2v"], value="t2v", label="Mode")
            prompt_text = gr.Textbox(
                label="Prompt or JSON caption", lines=6,
                placeholder='A young woman smiling at the camera in a bright apartment…\n'
                            'or paste a full {"caption": {…}} JSON block',
            )
            image = gr.Image(label="First frame (ti2v only)", type="pil", visible=False)
            negative = gr.Textbox(label="Negative prompt (optional; mode default if empty)", lines=2)
        with gr.Column(scale=2):
            with gr.Row():
                height = gr.Number(value=480, label="Height", precision=0)
                width = gr.Number(value=832, label="Width", precision=0)
            duration = gr.Slider(1, 5, value=2, step=1, label="Duration (s) — video modes")
            fps = gr.Slider(8, 30, value=24, step=1, label="FPS")
            steps = gr.Slider(10, 60, value=40, step=1, label="Steps")
            guidance = gr.Slider(1.0, 10.0, value=3.0, step=0.5, label="Guidance scale")
            shift = gr.Slider(1.0, 12.0, value=3.0, step=0.5, label="Shift")
            seed = gr.Number(value=42, label="Seed", precision=0)
            batch_cfg = gr.Checkbox(value=False, label="Batch CFG (faster, less-tested here)")
    run = gr.Button("Generate", variant="primary")
    with gr.Row():
        out_image = gr.Image(label="Image (t2i)")
        out_video = gr.Video(label="Video (t2v / ti2v)")

    mode.change(_toggle_image, inputs=mode, outputs=image)
    run.click(
        generate,
        inputs=[mode, prompt_text, image, height, width, duration, fps,
                steps, guidance, shift, seed, negative, batch_cfg],
        outputs=[out_image, out_video],
        concurrency_limit=1,  # one generation at a time (single GPU)
    )


if __name__ == "__main__":
    demo.queue(max_size=8).launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
    )
