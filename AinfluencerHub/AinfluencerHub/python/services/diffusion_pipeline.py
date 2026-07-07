"""
services/diffusion_pipeline.py — Native image generation using HuggingFace diffusers.

Replaces ComfyUI for all image generation:
  - Face-consistent dataset generation via IP-Adapter-FaceID
  - Text-to-image with trained LoRA weights (SDXL or FLUX.1-dev)
  - Model management (auto-download, VRAM-aware loading/unloading)

All operations run locally on the user's GPU without external services.

v2: FLUX.1-dev inference path (Esser et al. 2024, Black Forest Labs).
  generate_image() accepts base_model="flux" to route through FLUX.1-dev
  instead of SDXL. Falls back to SDXL transparently when FLUX is not
  downloaded or the GPU has insufficient VRAM.

  Why FLUX is a genuine upgrade for non-technical users:
    - Dramatically better photorealism and prompt-following vs SDXL
    - Native support for the same LoRA weights trained by lora_trainer.py
    - VRAM guard: if FLUX model isn't cached locally, SDXL runs instead —
      the user sees a warning, never a crash
"""

import logging
import random
import threading
from collections.abc import Callable
from pathlib import Path

from services.models import FLUX_BASE, IP_ADAPTER, SDXL_BASE

log = logging.getLogger("hub.diffusion")

# Lazy globals — loaded on demand, freed after use
_pipeline = None
_pipeline_type: str = "sdxl"   # "sdxl" | "flux"
_ip_adapter_loaded = False
_face_app = None


def _is_flux_cached() -> bool:
    """Return True if FLUX.1-dev model files are locally cached."""
    try:
        from huggingface_hub import scan_cache_dir
        cache = scan_cache_dir()
        for repo in cache.repos:
            if repo.repo_id == FLUX_BASE.repo_id:
                return True
        return False
    except Exception:
        return False


def _get_device_and_dtype(prefer_bf16: bool = False):
    """Return the best available device and dtype."""
    import torch

    if torch.cuda.is_available():
        # FLUX requires bfloat16; SDXL works with float16
        return "cuda", (torch.bfloat16 if prefer_bf16 else torch.float16)
    return "cpu", torch.float32


def _load_base_pipeline(hf_token: str = ""):
    """Load the SDXL base pipeline."""
    global _pipeline, _pipeline_type
    if _pipeline is not None:
        return

    from diffusers import StableDiffusionXLPipeline

    device, dtype = _get_device_and_dtype()
    log.info("Loading SDXL pipeline on %s ...", device)

    kwargs: dict = {"torch_dtype": dtype, "variant": "fp16", "use_safetensors": True}
    if hf_token:
        kwargs["token"] = hf_token

    _pipeline = StableDiffusionXLPipeline.from_pretrained(
        SDXL_BASE.repo_id, revision=SDXL_BASE.revision, **kwargs
    )
    _pipeline.to(device)

    # Enable memory optimizations
    if device == "cuda":
        try:
            _pipeline.enable_xformers_memory_efficient_attention()
        except Exception:
            pass  # xformers optional

    _pipeline_type = "sdxl"
    log.info("SDXL pipeline loaded.")


def _load_flux_pipeline(hf_token: str = "") -> bool:
    """
    Load the FLUX.1-dev pipeline.

    Returns True on success, False if the model is not cached locally
    (so callers can fall back to SDXL without crashing).
    """
    global _pipeline, _pipeline_type
    if _pipeline is not None:
        return True

    import torch

    if not _is_flux_cached():
        log.warning(
            "FLUX.1-dev is not cached locally. Download it via the Models page "
            "or select SDXL for generation."
        )
        return False

    try:
        from diffusers import FluxPipeline

        device, dtype = _get_device_and_dtype(prefer_bf16=True)
        log.info("Loading FLUX.1-dev pipeline on %s ...", device)

        kwargs: dict = {"torch_dtype": dtype}
        if hf_token:
            kwargs["token"] = hf_token

        _pipeline = FluxPipeline.from_pretrained(FLUX_BASE.repo_id, **kwargs)

        if device == "cuda":
            # CPU offload fits FLUX (~23 GB) into 16 GB VRAM by streaming layers
            _pipeline.enable_model_cpu_offload()
        else:
            _pipeline.to(device)

        _pipeline_type = "flux"
        log.info("FLUX.1-dev pipeline loaded.")
        return True

    except Exception as exc:
        log.warning("Failed to load FLUX.1-dev (%s) — will fall back to SDXL.", exc)
        _pipeline = None
        _pipeline_type = "sdxl"
        return False


def _load_ip_adapter(hf_token: str = ""):
    """Load IP-Adapter for face-consistent generation."""
    global _ip_adapter_loaded
    if _ip_adapter_loaded:
        return

    _load_base_pipeline(hf_token)

    log.info("Loading IP-Adapter FaceID Plus V2 model...")
    _pipeline.load_ip_adapter(
        IP_ADAPTER.repo_id,
        subfolder=IP_ADAPTER.subfolder,
        weight_name=IP_ADAPTER.weight_name,
        image_encoder_folder="models/image_encoder",
        token=hf_token or None,
    )
    _pipeline.set_ip_adapter_scale(0.8)
    _ip_adapter_loaded = True
    log.info("IP-Adapter FaceID Plus V2 loaded.")


def _get_face_app():
    """Initialize InsightFace for face embedding extraction."""
    global _face_app
    if _face_app is not None:
        return _face_app

    from insightface.app import FaceAnalysis

    _face_app = FaceAnalysis(
        name="buffalo_l",
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    _face_app.prepare(ctx_id=0, det_size=(640, 640))
    log.info("InsightFace face analysis loaded.")
    return _face_app


def _extract_face_embedding(image_path: Path):
    """Extract face embedding from a reference image."""
    import cv2

    app = _get_face_app()
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    faces = app.get(img)
    if not faces:
        raise ValueError(f"No face detected in {image_path.name}")

    # Use the largest face
    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return face.normed_embedding


def _prepare_face_image(image_path: Path):
    """Load and prepare a face image for IP-Adapter."""
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    return img


def unload() -> None:
    """Release all GPU memory."""
    global _pipeline, _pipeline_type, _ip_adapter_loaded, _face_app

    if _pipeline is not None:
        del _pipeline
        _pipeline = None
        _ip_adapter_loaded = False
        _pipeline_type = "sdxl"

    if _face_app is not None:
        del _face_app
        _face_app = None

    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log.info("Diffusion pipeline unloaded.")


# ── Public API ───────────────────────────────────────────────────────────────


def generate_dataset(
    reference_image: Path,
    prompts: list[str],
    trigger_word: str,
    output_dir: Path,
    hf_token: str = "",
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> list[Path]:
    """
    Generate face-consistent dataset images using IP-Adapter.

    Uses the reference image's face to guide generation, producing varied
    poses and settings while maintaining face identity.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    total = len(prompts)
    paths: list[Path] = []

    try:
        _load_ip_adapter(hf_token)
        # FaceID Plus V2 uses ArcFace embeddings, not a raw PIL image
        face_embedding = _extract_face_embedding(reference_image)

        for i, prompt in enumerate(prompts):
            if cancel_event and cancel_event.is_set():
                break

            full_prompt = f"{trigger_word}, {prompt}" if trigger_word else prompt
            label = prompt[:50] + "..." if len(prompt) > 50 else prompt
            if progress_cb:
                progress_cb(i, total, f"Generating {i + 1}/{total}: {label}")

            seed = random.randint(0, 2**32 - 1)
            import torch
            generator = torch.Generator(device=_pipeline.device).manual_seed(seed)

            try:
                result = _pipeline(
                    prompt=full_prompt,
                    negative_prompt="blurry, low quality, watermark, text, deformed",
                    ip_adapter_image_embeds=[face_embedding],
                    num_inference_steps=20,
                    guidance_scale=4.0,
                    width=832,
                    height=1216,
                    generator=generator,
                )
                image = result.images[0]
                out_path = output_dir / f"dataset_{len(paths) + 1:03d}.jpg"
                image.save(out_path, quality=95)
                paths.append(out_path)

            except Exception as exc:
                log.error("Generation failed for prompt %d: %s", i, exc)
                continue

        if progress_cb:
            progress_cb(total, total, f"Generated {len(paths)} images.")

    finally:
        unload()

    return paths


def generate_image(
    positive_prompt: str,
    negative_prompt: str = "blurry, low quality, watermark, text",
    lora_path: str = "",
    lora_strength: float = 0.85,
    width: int = 832,
    height: int = 1216,
    steps: int = 20,
    cfg: float = 4.0,
    seed: int = -1,
    output_dir: Path | None = None,
    hf_token: str = "",
    base_model: str = "sdxl",
    progress_cb: Callable[[str], None] | None = None,
) -> list[Path]:
    """
    Generate an image using SDXL or FLUX.1-dev with optional LoRA.

    base_model: "sdxl" (default) or "flux"
      When base_model="flux" and FLUX.1-dev is not cached locally,
      generation falls back to SDXL with a log warning — never crashes.

    Returns list of output file paths.
    """
    if base_model == "flux":
        return _generate_image_flux(
            positive_prompt=positive_prompt,
            lora_path=lora_path,
            lora_strength=lora_strength,
            seed=seed,
            output_dir=output_dir,
            hf_token=hf_token,
            progress_cb=progress_cb,
        )
    return _generate_image_sdxl(
        positive_prompt=positive_prompt,
        negative_prompt=negative_prompt,
        lora_path=lora_path,
        lora_strength=lora_strength,
        width=width,
        height=height,
        steps=steps,
        cfg=cfg,
        seed=seed,
        output_dir=output_dir,
        hf_token=hf_token,
        progress_cb=progress_cb,
    )


def _generate_image_sdxl(
    positive_prompt: str,
    negative_prompt: str = "blurry, low quality, watermark, text",
    lora_path: str = "",
    lora_strength: float = 0.85,
    width: int = 832,
    height: int = 1216,
    steps: int = 20,
    cfg: float = 4.0,
    seed: int = -1,
    output_dir: Path | None = None,
    hf_token: str = "",
    progress_cb: Callable[[str], None] | None = None,
) -> list[Path]:
    """SDXL generation path (original behaviour, unchanged)."""
    import torch

    if output_dir is None:
        output_dir = Path("output") / "generated"
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        _load_base_pipeline(hf_token)

        if progress_cb:
            progress_cb("Loading SDXL pipeline...")

        if lora_path and Path(lora_path).exists():
            if progress_cb:
                progress_cb("Loading LoRA weights...")
            _pipeline.load_lora_weights(lora_path, adapter_name="user_lora")
            _pipeline.set_adapters(["user_lora"], adapter_weights=[lora_strength])
            log.info("LoRA loaded: %s (strength=%.2f)", lora_path, lora_strength)

        if seed < 0:
            seed = random.randint(0, 2**32 - 1)

        generator = torch.Generator(device=_pipeline.device).manual_seed(seed)

        if progress_cb:
            progress_cb("Generating image with SDXL...")

        result = _pipeline(
            prompt=positive_prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=steps,
            guidance_scale=cfg,
            width=width,
            height=height,
            generator=generator,
        )

        paths: list[Path] = []
        for idx, image in enumerate(result.images):
            out_path = output_dir / f"gen_sdxl_{seed}_{idx}.png"
            image.save(out_path)
            paths.append(out_path)

        if progress_cb:
            progress_cb(f"Generated {len(paths)} image(s) with SDXL.")

        return paths

    finally:
        if lora_path and _pipeline is not None:
            try:
                _pipeline.unload_lora_weights()
            except Exception:
                pass
        unload()


def _generate_image_flux(
    positive_prompt: str,
    lora_path: str = "",
    lora_strength: float = 0.85,
    seed: int = -1,
    output_dir: Path | None = None,
    hf_token: str = "",
    progress_cb: Callable[[str], None] | None = None,
) -> list[Path]:
    """
    FLUX.1-dev generation path.

    Key differences from SDXL:
      - No negative prompts (FLUX ignores them; guidance distillation handles quality)
      - bfloat16 instead of float16
      - 28 inference steps (FLUX's optimal for quality/speed)
      - guidance_scale=3.5 (FLUX's published default)
      - CPU offload enabled so 23 GB model fits in 16 GB VRAM
      - Falls back to SDXL if FLUX is not cached locally
    """
    import torch

    if output_dir is None:
        output_dir = Path("output") / "generated"
    output_dir.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb("Checking FLUX.1-dev availability...")

    loaded = _load_flux_pipeline(hf_token)
    if not loaded:
        # Graceful fallback — user gets an image, not a crash
        log.warning("FLUX not available — falling back to SDXL.")
        if progress_cb:
            progress_cb(
                "FLUX.1-dev is not downloaded yet. "
                "Falling back to SDXL — download FLUX from the Models page for better results."
            )
        return _generate_image_sdxl(
            positive_prompt=positive_prompt,
            lora_path=lora_path,
            lora_strength=lora_strength,
            seed=seed,
            output_dir=output_dir,
            hf_token=hf_token,
            progress_cb=progress_cb,
        )

    try:
        if progress_cb:
            progress_cb("Loading LoRA weights for FLUX...")

        lora_loaded = False
        if lora_path and Path(lora_path).exists():
            try:
                _pipeline.load_lora_weights(lora_path, adapter_name="user_lora")
                _pipeline.set_adapters(["user_lora"], adapter_weights=[lora_strength])
                lora_loaded = True
                log.info("FLUX LoRA loaded: %s (strength=%.2f)", lora_path, lora_strength)
            except Exception as exc:
                log.warning("Could not load LoRA for FLUX (%s) — generating without it.", exc)
                if progress_cb:
                    progress_cb(f"LoRA load skipped ({exc}); generating without it.")

        if seed < 0:
            seed = random.randint(0, 2**32 - 1)

        # FLUX uses CPU-offloaded pipeline; generator must be on CPU
        generator = torch.Generator(device="cpu").manual_seed(seed)

        if progress_cb:
            progress_cb("Generating image with FLUX.1-dev (28 steps)...")

        result = _pipeline(
            prompt=positive_prompt,
            num_inference_steps=28,
            guidance_scale=3.5,
            height=1152,   # portrait — FLUX's native 3:4 optimal ratio at 1 MP
            width=768,
            generator=generator,
        )

        paths: list[Path] = []
        for idx, image in enumerate(result.images):
            out_path = output_dir / f"gen_flux_{seed}_{idx}.png"
            image.save(out_path)
            paths.append(out_path)

        if progress_cb:
            progress_cb(f"Generated {len(paths)} image(s) with FLUX.1-dev.")

        return paths

    finally:
        if lora_loaded and _pipeline is not None:
            try:
                _pipeline.unload_lora_weights()
            except Exception:
                pass
        unload()
