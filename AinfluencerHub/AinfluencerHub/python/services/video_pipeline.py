"""
services/video_pipeline.py — Native video generation using HuggingFace diffusers.

Replaces ComfyUI's Wan2.1 I2V workflow with a native diffusers pipeline.
Supports image-to-video generation using Wan2.1 or CogVideoX as a fallback.

All operations run locally on the user's GPU without external services.
"""

import logging
import random
from collections.abc import Callable
from pathlib import Path

from services.models import COGVIDEO, LTX_VIDEO, WAN_VIDEO

log = logging.getLogger("hub.video")

WAN_MODEL_ID = WAN_VIDEO.repo_id
COGVIDEO_MODEL_ID = COGVIDEO.repo_id
LTX_MODEL_ID = LTX_VIDEO.repo_id

# Lazy global
_pipeline = None
_pipeline_type = None


def _make_step_callback(
    progress_cb: Callable[[str], None] | None,
    total_steps: int,
) -> Callable | None:
    """
    Build a diffusers callback_on_step_end that reports denoising progress.

    Fires after each denoising step and calls progress_cb with a human-readable
    percentage string.  Returns None when progress_cb is None so callers can
    skip wiring up the callback entirely.

    The callback must return callback_kwargs unchanged — diffusers uses this
    to optionally inject modified tensors; we never modify them.
    """
    if progress_cb is None or total_steps <= 0:
        return None

    def _cb(pipe, step_index: int, timestep, callback_kwargs: dict) -> dict:
        try:
            pct = int((step_index + 1) / total_steps * 100)
            progress_cb(f"Generating video... {pct}%")
        except Exception:
            pass  # never let a progress callback interrupt generation
        return callback_kwargs

    return _cb


def _get_device_and_dtype():
    """Return the best available device and dtype."""
    import torch

    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    return "cpu", torch.float32


def _pick_default_model_id() -> str:
    """Select the best video model based on available VRAM.

    LTX-Video needs ~8 GB VRAM (13 GB download); Wan2.1 needs ~16 GB (28 GB download).
    Falls back to LTX-Video when VRAM is unknown to avoid OOM on modest GPUs.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return LTX_MODEL_ID
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if vram_gb >= 12:
            log.info("VRAM %.1f GB ≥ 12 GB — using Wan2.1", vram_gb)
            return WAN_MODEL_ID
        log.info(
            "VRAM %.1f GB < 12 GB — selecting LTX-Video (~8 GB) instead of Wan2.1 (~16 GB)",
            vram_gb,
        )
        return LTX_MODEL_ID
    except Exception:
        log.warning("Could not detect VRAM; defaulting to LTX-Video for safety.")
        return LTX_MODEL_ID


def _load_pipeline(model_id: str = "", hf_token: str = ""):
    """Load the video generation pipeline."""
    global _pipeline, _pipeline_type

    if _pipeline is not None:
        return


    device, dtype = _get_device_and_dtype()

    if not model_id:
        model_id = _pick_default_model_id()

    log.info("Loading video pipeline: %s on %s ...", model_id, device)

    kwargs: dict = {"torch_dtype": dtype}
    if hf_token:
        kwargs["token"] = hf_token

    if "CogVideo" in model_id:
        from diffusers import CogVideoXImageToVideoPipeline

        _pipeline = CogVideoXImageToVideoPipeline.from_pretrained(
            model_id, **kwargs
        )
        _pipeline_type = "cogvideo"
    elif "LTX" in model_id or "ltx" in model_id.lower():
        from diffusers import LTXImageToVideoPipeline

        _pipeline = LTXImageToVideoPipeline.from_pretrained(model_id, **kwargs)
        _pipeline_type = "ltx"
    else:
        # Wan2.1 pipeline
        from diffusers import AutoPipelineForVideoGeneration

        _pipeline = AutoPipelineForVideoGeneration.from_pretrained(
            model_id, **kwargs
        )
        _pipeline_type = "wan"

    # Enable CPU offloading for large models
    if device == "cuda":
        _pipeline.enable_model_cpu_offload()
    else:
        _pipeline.to(device)

    log.info("Video pipeline loaded: %s", _pipeline_type)


def unload() -> None:
    """Release all GPU memory."""
    global _pipeline, _pipeline_type

    if _pipeline is not None:
        del _pipeline
        _pipeline = None
        _pipeline_type = None

    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log.info("Video pipeline unloaded.")


def generate_video(
    image_path: Path,
    prompt: str,
    output_dir: Path,
    model_id: str = "",
    hf_token: str = "",
    num_frames: int = 81,
    steps: int = 20,
    cfg: float = 5.0,
    seed: int = -1,
    progress_cb: Callable[[str], None] | None = None,
) -> Path | None:
    """
    Generate a video from a still image.

    Args:
        image_path:   Source image to animate.
        prompt:       Motion/scene description.
        output_dir:   Where to save the output video.
        model_id:     HuggingFace model ID (defaults to VRAM-appropriate model).
        hf_token:     HuggingFace token for model download.
        num_frames:   Number of video frames to generate.
        steps:        Diffusion inference steps.
        cfg:          Guidance scale.
        seed:         Random seed (-1 for random).
        progress_cb:  Callback for status messages.

    Returns:
        Path to the generated video, or None on failure.
    """
    import torch
    from PIL import Image

    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        if progress_cb:
            progress_cb("Loading video model (this may take a few minutes on first run)...")

        _load_pipeline(model_id, hf_token)

        if progress_cb:
            progress_cb("Preparing source image...")

        # Load and resize source image — resolution depends on model
        source = Image.open(image_path).convert("RGB")
        if _pipeline_type == "ltx":
            source = source.resize((768, 512), Image.LANCZOS)
        else:
            source = source.resize((832, 480), Image.LANCZOS)

        if seed < 0:
            seed = random.randint(0, 2**32 - 1)
        generator = torch.Generator(device="cpu").manual_seed(seed)

        if progress_cb:
            progress_cb("Generating video... 0%")

        # Build a per-step progress callback so the UI shows real percentage
        # instead of a static spinner. Falls back cleanly on older diffusers
        # versions or pipelines that don't support callback_on_step_end.
        _step_cb = _make_step_callback(progress_cb, steps)
        _cb_kwargs: dict = {}
        if _step_cb is not None:
            _cb_kwargs["callback_on_step_end"] = _step_cb
            _cb_kwargs["callback_on_step_end_tensor_inputs"] = []

        if _pipeline_type == "ltx":
            result = _pipeline(
                image=source,
                prompt=prompt,
                negative_prompt="worst quality, inconsistent motion, blurry, jittery",
                num_frames=num_frames,
                num_inference_steps=steps,
                guidance_scale=cfg,
                generator=generator,
                **_cb_kwargs,
            )
        else:
            result = _pipeline(
                image=source,
                prompt=prompt,
                negative_prompt="",
                num_frames=num_frames,
                num_inference_steps=steps,
                guidance_scale=cfg,
                generator=generator,
                **_cb_kwargs,
            )

        # Export frames to video
        if progress_cb:
            progress_cb("Saving video...")

        from diffusers.utils import export_to_video

        out_path = output_dir / f"video_{image_path.stem}_{seed}.mp4"
        export_to_video(result.frames[0], str(out_path), fps=24)

        if progress_cb:
            progress_cb("Video created successfully.")

        return out_path

    except Exception as exc:
        log.error("Video generation failed: %s", exc)
        if progress_cb:
            progress_cb(f"Error: {str(exc)[:200]}")
        return None

    finally:
        unload()
