import os
import threading
from datetime import datetime
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

# Protects the Stable Diffusion pipeline from concurrent access.
# The underlying C-level CUDA / CPU kernels are not thread-safe, so any
# parallel Streamlit session that calls generate_dummy_image() must wait.
_image_lock = threading.Lock()
_ROOT = Path(__file__).resolve().parent.parent
_SD_PATH = _ROOT / "models" / "sd15"


def _check_dependencies():
    """Check if torch and diffusers are available."""
    try:
        import torch  # noqa: F401
        from diffusers import StableDiffusionPipeline  # noqa: F401
        return True
    except ImportError:
        return False


def sd_model_exists():
    return (_SD_PATH / "model_index.json").is_file()


def image_gen_status():
    """Return (code, message) for workshop UI."""
    if not _check_dependencies():
        return "missing_package", (
            "Image packages missing. Run: pip install torch diffusers transformers accelerate"
        )
    if not sd_model_exists():
        return "missing_model", (
            "SD 1.5 model missing. Run: python download_model.py "
            "(or only the Stable Diffusion step)"
        )
    return "ready", "Stable Diffusion ready for local image generation."


IMAGE_GEN_AVAILABLE = _check_dependencies()


@lru_cache(maxsize=1)
def load_model():
    """Load the Stable Diffusion pipeline. Requires torch + diffusers."""
    import torch
    from diffusers import StableDiffusionPipeline
    from diffusers.utils import logging as diffusers_logging

    if not sd_model_exists():
        raise FileNotFoundError(f"SD model not found at {_SD_PATH}")

    # Silence Diffusers / Transformers logging noise, especially under Streamlit.
    diffusers_logging.set_verbosity_error()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(
        str(_SD_PATH),
        local_files_only=True,
        safety_checker=None,
        torch_dtype=dtype,
    )

    pipe.to(device)

    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception:
        pass

    try:
        pipe.enable_attention_slicing()
    except Exception:
        pass

    try:
        pipe.enable_vae_slicing()
    except Exception:
        pass

    return pipe


def generate_dummy_image(topic, dataset_num, num_inference_steps=25):
    """Generate a topic-related image using Stable Diffusion.

    Args:
        topic: The subject to generate an image for.
        dataset_num: Dataset set number (used in the output filename).
        num_inference_steps: Number of diffusion steps (minimum 20 for usable output).

    Returns:
        File path of the saved image, or None if dependencies are missing.
    """
    import torch

    if not IMAGE_GEN_AVAILABLE:
        return None

    pipe = load_model()

    # Clamp to a sensible minimum so callers can't accidentally produce noise
    num_inference_steps = max(num_inference_steps, 20)

    with _image_lock:
        with torch.inference_mode():
            image = pipe(
                prompt=f"{topic}, realistic, high quality, detailed",
                num_inference_steps=num_inference_steps,
                guidance_scale=7.5,
                height=512,
                width=512,
            ).images[0]

    output_dir = _ROOT / "outputs" / "images"
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = output_dir / f"dataset_{dataset_num}_{timestamp}.png"

    image.save(file_path)
    return str(file_path)