"""Warm-model Gradio UI for LingBot-Video MoE-30B-A3B.

Loads the diffusers pipeline ONCE (kept in VRAM) and serves t2i / t2v / ti2v by
reusing the repo's own tested helpers (lingbot_video.runner). The image-to-video
pipeline shares the already-loaded modules, so it costs no extra VRAM.

Two-stage (base -> refiner) is supported on a single GPU by SWAPPING only the
~60GB transformer in place (base `transformer/` <-> `refiner/`) while keeping the
shared VAE + text-encoder resident. Base and refiner never coexist in VRAM.

Env: MODEL_DIR, OUTPUT_DIR, GRADIO_SERVER_NAME, GRADIO_SERVER_PORT.
"""
from __future__ import annotations

import gc
import json
import os
import threading
import time
from pathlib import Path

import torch
import gradio as gr

# torch.compile is lazy (compiles on first forward), so inductor/triton errors
# surface deep inside the pipeline call. Fall back to eager on any such error
# instead of crashing the generation.
try:
    import torch._dynamo
    torch._dynamo.config.suppress_errors = True
except Exception:
    pass

from lingbot_video import runner
from lingbot_video.utils import (
    caption_from_sample,
    num_frames_from_duration,
    load_refiner_video_tensor,
    load_first_frame_condition_tensor,
    prepare_refiner_latent,
)
from lingbot_video.pipeline_lingbot_video import (
    DEFAULT_NEGATIVE_PROMPT,
    DEFAULT_NEGATIVE_PROMPT_IMAGE,
)
from lingbot_video.pipeline_lingbot_video_i2v import LingBotVideoImageToVideoPipeline
from lingbot_video.transformer_lingbot_video import LingBotVideoTransformer3DModel

MODEL_DIR = os.environ.get("MODEL_DIR", "/models/lingbot-video-moe-30b-a3b")
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/work/outputs"))
DTYPE_MAP = {
    "default": torch.bfloat16,
    "transformer": torch.bfloat16,
    "text_encoder": torch.bfloat16,
    "vae": torch.float32,
}

# base pipe (t2i/t2v), i2v pipe (ti2v), which transformer weights are resident,
# and whether the resident transformer is currently torch.compile-wrapped
_state: dict[str, object] = {"base": None, "i2v": None, "active_tf": None, "compiled_for": None}
_lock = threading.Lock()


def _log(msg: str) -> None:
    print(f"[ui] {msg}", flush=True)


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
            _state["active_tf"] = "base"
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


def _activate_transformer(which: str):
    """Make `which` ('base'|'refiner') the resident transformer on both pipes.

    Frees the current transformer first so only one ~60GB DiT is ever in VRAM.
    """
    base = _ensure_base()
    if _state["active_tf"] == which:
        return
    with _lock:
        if _state["active_tf"] == which:
            return
        subfolder = "transformer" if which == "base" else "refiner"
        if not (Path(MODEL_DIR) / subfolder).is_dir():
            raise gr.Error(f"Model has no `{subfolder}/` folder at {MODEL_DIR}.")
        # drop references from both pipes and free VRAM before loading the next one
        base.transformer = None
        if _state["i2v"] is not None:
            _state["i2v"].transformer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        tf = LingBotVideoTransformer3DModel.from_pretrained(
            MODEL_DIR, subfolder=subfolder, torch_dtype=DTYPE_MAP["transformer"]
        ).to(_device())
        base.transformer = tf
        if _state["i2v"] is not None:
            _state["i2v"].transformer = tf
        _state["active_tf"] = which
        _state["compiled_for"] = None  # freshly loaded weights are un-compiled


def _ensure_compiled(which: str):
    """torch.compile the resident transformer (experimental). Falls back to eager on error."""
    if _state.get("compiled_for") == which:
        return
    base = _state["base"]
    tf = base.transformer
    try:
        _log("torch.compile: tracing transformer — the FIRST generation will be slow while it "
             "compiles; changing resolution/duration may re-trigger it")
        compiled = torch.compile(tf, mode="default")
        base.transformer = compiled
        if _state["i2v"] is not None:
            _state["i2v"].transformer = compiled
        _state["compiled_for"] = which
    except Exception as exc:  # never let compile break generation
        _log(f"torch.compile failed ({exc}); running eager")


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


def _encode_conditions(pipe, mode, prompt, negative, image_pil, height, width, device):
    """Encode text (+ image for ti2v) with the text-encoder attached & on GPU.

    Returns (cond_cache_cpu, image_tensor_cpu_or_None). The caller is responsible
    for parking/detaching the text-encoder afterwards via _detach_text_encoder().
    """
    te = getattr(pipe, "text_encoder", None)
    if te is not None:
        te.to(device)
    if mode == "ti2v":
        return runner._cache_ti2v_prompt_conditions(
            pipe, prompt, negative, image_pil,
            height=int(height), width=int(width),
            device=device, null_cond_clone_zero=False,
        )  # (cache, pixel_cpu)
    cache = runner._cache_prompt_conditions(
        pipe, prompt, negative, device=device, null_cond_clone_zero=False
    )
    return cache, None


def _detach_text_encoder():
    """Move the text-encoder to CPU AND detach it from the pipes.

    Detaching (not just .to('cpu')) is essential: diffusers derives the pipeline's
    execution device by iterating a *set* of module names (hash-randomized per
    process), so a CPU text-encoder can non-deterministically make the pipeline
    think it runs on CPU. Removing it entirely keeps device detection on the GPU
    transformer/VAE. Returns the module so it can be re-attached later.
    """
    base = _state["base"]
    te = getattr(base, "text_encoder", None)
    if te is None:
        return None
    te.to("cpu")
    base.text_encoder = None
    if _state["i2v"] is not None:
        _state["i2v"].text_encoder = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _log("offload: text-encoder parked on CPU + detached")
    return te


def _attach_text_encoder(te):
    """Re-attach a previously detached text-encoder to the pipes (leaves it on CPU)."""
    if te is None:
        return
    _state["base"].text_encoder = te
    if _state["i2v"] is not None:
        _state["i2v"].text_encoder = te


def _run_refiner(base_output, mode, prompt, negative, image_path, base_h, base_w,
                 r_h, r_w, r_steps, r_guidance, r_shift, r_t_thresh, r_sigma_tail,
                 seed, fps, offload=True):
    """Second pass: re-encode the base video, renoise to t_thresh, denoise at high res.

    Assumes the *refiner* transformer is already resident on the base pipe.
    Mirrors lingbot_video.runner's refiner block (single-GPU, no parallel/FSDP).
    """
    pipe = _state["base"]
    device = _device()
    gen = torch.Generator(device=device).manual_seed(int(seed))
    vae_tc = getattr(pipe, "vae_scale_factor_temporal", 4)

    lowres_video, meta = load_refiner_video_tensor(
        str(base_output), int(r_h), int(r_w), sample_fps=int(fps), vae_tc=vae_tc, max_frames=None
    )
    first_frame = mode == "ti2v"
    cond_latent = None
    with torch.no_grad():
        x_up = pipe.encode_video_latent(lowres_video, generator=gen)
        if first_frame:
            cond_pixels = load_first_frame_condition_tensor(
                image_path, int(r_h), int(r_w), geometry_height=int(base_h), geometry_width=int(base_w)
            )
            clean_x0 = pipe.encode_video_latent(cond_pixels, generator=gen)
            cond_latent = clean_x0[:, :, 0:1].contiguous()
            x_up[:, :, 0:1] = cond_latent.to(dtype=x_up.dtype)
            del cond_pixels, clean_x0
        noise = torch.randn(x_up.shape, device=device, dtype=x_up.dtype, generator=gen)
        init_latent = prepare_refiner_latent(x_up, noise, float(r_t_thresh))
    del lowres_video, x_up, noise
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    null_clone = True  # runner default (refiner_no_null_cond_clone_zero unset)
    _log("refiner: encoding text conditions")
    te = getattr(pipe, "text_encoder", None)
    if te is not None:
        te.to(device)
    cond_cache = runner._cache_prompt_conditions(
        pipe, prompt, negative, device=device, null_cond_clone_zero=null_clone
    )
    saved_te = _detach_text_encoder() if offload else None
    call = dict(
        prompt=prompt,
        negative_prompt=negative,
        height=int(r_h),
        width=int(r_w),
        num_frames=int(meta["sample_frame"]),
        num_inference_steps=int(r_steps),
        guidance_scale=float(r_guidance),
        shift=float(r_shift),
        t_thresh=float(r_t_thresh),
        refiner_sigma_tail_steps=int(r_sigma_tail),
        generator=gen,
        latents=init_latent,
        output_type="np",
        batch_cfg=False,  # needs FA3 (unavailable on sm_120)
        null_cond_clone_zero=null_clone,
        # VAE stays resident (see base pass) — its ~0.5GB isn't worth the restore risk.
        **runner._condition_call_kwargs(cond_cache, device),
    )
    if cond_latent is not None:
        call["cond_latent"] = cond_latent
    try:
        pipe.set_progress_bar_config(disable=False, desc="refiner denoise")
    except Exception:
        pass
    _log(f"refiner pass start: {int(r_w)}x{int(r_h)} frames={int(meta['sample_frame'])} steps={int(r_steps)}")
    _t = time.time()
    try:
        with torch.no_grad():
            result = pipe(**call)
    finally:
        _attach_text_encoder(saved_te)
    _log(f"refiner pass done in {time.time() - _t:.1f}s")
    frames = runner._extract_frames(result)
    out = OUTPUT_DIR / f"{Path(base_output).stem}_refined.mp4"
    runner._save_frames(frames, mode, out, int(fps))
    _log(f"saved refined -> {out}")
    return str(out)


def generate(
    mode, prompt_text, image, height, width, duration, fps,
    steps, guidance, shift, seed, negative, offload, compile_tf,
    refine, r_h, r_w, r_steps, r_guidance, r_shift, r_t_thresh, r_sigma_tail,
    progress=gr.Progress(track_tqdm=False),  # True crashes on this pipeline's progress_bar/enumerate use
):
    progress(0.0, desc="Loading model (first run loads ~60GB, can take minutes)…")
    prompt = _resolve_prompt(prompt_text)
    neg = (negative or "").strip() or (
        DEFAULT_NEGATIVE_PROMPT_IMAGE if mode == "t2i" else DEFAULT_NEGATIVE_PROMPT
    )
    height, width = int(height), int(width)
    do_refine = bool(refine) and mode != "t2i"

    if mode == "t2i":
        num_frames = 1
    else:
        num_frames = num_frames_from_duration(float(duration), int(fps))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{mode}_{int(time.time())}_{int(seed)}"

    # --- base pass (ensure the BASE transformer is resident) ---
    _activate_transformer("base")
    if compile_tf:
        _ensure_compiled("base")
    generator = torch.Generator(device=_device()).manual_seed(int(seed))
    call = dict(
        prompt=prompt, negative_prompt=neg, height=height, width=width,
        num_frames=num_frames, num_inference_steps=int(steps),
        guidance_scale=float(guidance), shift=float(shift),
        generator=generator, output_type="np", batch_cfg=False,  # needs FA3 (unavailable on sm_120)
    )

    image_path = None
    if mode == "ti2v":
        pipe = _ensure_i2v()
        img = (image if image is not None else runner._make_default_image(height, width)).convert("RGB")
        image_path = OUTPUT_DIR / f"{stem}_input.png"
        img.save(image_path)
        call["image"] = img
    else:
        pipe = _ensure_base()

    # Offload: encode the prompt with the text-encoder, then detach+park it (and the
    # VAE) so the denoise runs without them resident (~10GB freed).
    saved_te = None
    if offload:
        cond_cache, img_tensor_cpu = _encode_conditions(
            pipe, mode, prompt, neg,
            (img if mode == "ti2v" else None), height, width, _device(),
        )
        call.update(runner._condition_call_kwargs(cond_cache, _device()))
        # NB: we do NOT offload the VAE — its weights are only ~0.5GB, so parking
        # it saves nothing meaningful and the pipeline's restore-before-decode is
        # fragile. Keep it resident. The ~9GB win is the text-encoder detach below.
        if mode == "ti2v" and img_tensor_cpu is not None:
            call["image_tensor"] = img_tensor_cpu.to(_device())
        saved_te = _detach_text_encoder()
    elif getattr(pipe, "text_encoder", None) is not None:
        pipe.text_encoder.to(_device())

    progress(0.25, desc=f"Base pass ({mode}, {num_frames} frame(s), {steps} steps)…")
    try:
        pipe.set_progress_bar_config(disable=False, desc=f"{mode} base denoise")
    except Exception:
        pass
    _log(f"base pass start: {mode} {width}x{height} frames={num_frames} steps={steps} seed={seed}")
    _t0 = time.time()
    try:
        with torch.no_grad():
            result = pipe(**call)
    finally:
        _attach_text_encoder(saved_te)  # restore for the next generation / refiner
    _log(f"base pass done in {time.time() - _t0:.1f}s")
    frames = runner._extract_frames(result)

    if mode == "t2i":
        out = OUTPUT_DIR / f"{stem}.png"
        runner._save_frames(frames, mode, out, int(fps))
        return str(out), None

    base_out = OUTPUT_DIR / f"{stem}.mp4"
    runner._save_frames(frames, mode, base_out, int(fps))
    del result, frames
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not do_refine:
        return None, str(base_out)

    # --- refiner pass (swap in the REFINER transformer, ~60GB disk load) ---
    progress(0.55, desc="Swapping in refiner transformer (~60GB load)…")
    _log("swapping transformer base -> refiner (~60GB disk load)")
    _ts = time.time()
    _activate_transformer("refiner")
    if compile_tf:
        _ensure_compiled("refiner")
    _log(f"refiner transformer resident in {time.time() - _ts:.1f}s")
    progress(0.7, desc=f"Refiner pass ({int(r_w)}x{int(r_h)}, {int(r_steps)} steps)…")
    refined = _run_refiner(
        base_out, mode, prompt, neg, image_path, height, width,
        r_h, r_w, r_steps, r_guidance, r_shift, r_t_thresh, r_sigma_tail,
        seed, fps, offload=True,
    )
    return None, refined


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
            offload = gr.Checkbox(
                value=True,
                label="Offload text-encoder to CPU during denoise (frees ~9GB; recommended)",
            )
            compile_tf = gr.Checkbox(
                value=False,
                label="torch.compile transformer (experimental; slow 1st run, may not help MoE)",
            )

    with gr.Accordion("Two-stage refiner (base → high-res second pass)", open=False):
        gr.Markdown(
            "Runs a second pass that upscales/refines the base video. On a single GPU this "
            "**swaps in the ~60GB refiner transformer** (a disk load each switch) — base and "
            "refiner never coexist in VRAM. Video modes only; heavier than the base pass."
        )
        refine = gr.Checkbox(value=False, label="Enable refiner (two-stage)")
        with gr.Row():
            r_w = gr.Number(value=1920, label="Refiner width", precision=0)
            r_h = gr.Number(value=1088, label="Refiner height", precision=0)
        with gr.Row():
            r_steps = gr.Slider(2, 20, value=8, step=1, label="Refiner steps")
            r_sigma_tail = gr.Slider(0, 6, value=2, step=1, label="Sigma tail steps")
        with gr.Row():
            r_guidance = gr.Slider(1.0, 10.0, value=3.0, step=0.5, label="Refiner guidance")
            r_shift = gr.Slider(1.0, 12.0, value=3.0, step=0.5, label="Refiner shift")
        r_t_thresh = gr.Slider(0.5, 0.99, value=0.85, step=0.01, label="t_thresh (renoise level)")

    run = gr.Button("Generate", variant="primary")
    with gr.Row():
        out_image = gr.Image(label="Image (t2i)")
        out_video = gr.Video(label="Video (t2v / ti2v; refined if enabled)")

    mode.change(_toggle_image, inputs=mode, outputs=image)
    run.click(
        generate,
        inputs=[mode, prompt_text, image, height, width, duration, fps,
                steps, guidance, shift, seed, negative, offload, compile_tf,
                refine, r_h, r_w, r_steps, r_guidance, r_shift, r_t_thresh, r_sigma_tail],
        outputs=[out_image, out_video],
        concurrency_limit=1,  # one generation at a time (single GPU)
    )


if __name__ == "__main__":
    demo.queue(max_size=8).launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        allowed_paths=["/work", str(OUTPUT_DIR)],  # let Gradio serve outputs from the mounted volume
    )
