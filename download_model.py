"""Download all required models for offline usage.

This script must be run once with an internet connection before using the app.
It downloads:
  1. TinyLlama 1.1B Chat GGUF model (for text generation)
  2. Stable Diffusion v1.5 (for image generation)
"""

import os
import urllib.request


def download_tinyllama():
    """Download the TinyLlama GGUF model file."""
    root = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(root, "models", "tinyllama")
    model_path = os.path.join(model_dir, "tinyllama.gguf")

    if os.path.exists(model_path) and os.path.getsize(model_path) > 1_000_000:
        print(f"[✓] TinyLlama model already exists at {model_path}")
        return

    os.makedirs(model_dir, exist_ok=True)

    url = (
        "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/"
        "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
    )
    print(f"[↓] Downloading TinyLlama GGUF model...")
    print(f"    URL: {url}")
    print(f"    Destination: {model_path}")
    print(f"    (This is ~670 MB and may take a few minutes)")

    urllib.request.urlretrieve(url, model_path)
    print(f"[✓] TinyLlama model downloaded successfully!")


def download_stable_diffusion():
    """Download the Stable Diffusion v1.5 model."""
    root = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(root, "models", "sd15")
    marker = os.path.join(model_dir, "model_index.json")

    if os.path.exists(marker):
        print(f"[✓] Stable Diffusion model already exists at {model_dir}")
        return

    print(f"[↓] Downloading Stable Diffusion v1.5 model...")
    print(f"    Destination: {model_dir}")
    print(f"    (This is ~4–5 GB and may take several minutes)")

    from diffusers import StableDiffusionPipeline

    # Prefer a mirror that stays available; falls back if needed
    repo_ids = (
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "runwayml/stable-diffusion-v1-5",
    )
    last_err = None
    for repo_id in repo_ids:
        try:
            print(f"    Trying {repo_id} ...")
            pipe = StableDiffusionPipeline.from_pretrained(
                repo_id,
                safety_checker=None,
            )
            os.makedirs(model_dir, exist_ok=True)
            pipe.save_pretrained(model_dir)
            print(f"[✓] Stable Diffusion model downloaded successfully!")
            return
        except Exception as exc:
            last_err = exc
            print(f"    Failed: {exc}")
    raise RuntimeError(f"Could not download SD 1.5: {last_err}")


if __name__ == "__main__":
    print("=" * 60)
    print("  Offline Synthetic Data Generator — Model Downloader")
    print("=" * 60)
    print()

    print("Step 1/2: TinyLlama (Text Generation)")
    print("-" * 40)
    download_tinyllama()
    print()

    print("Step 2/2: Stable Diffusion v1.5 (Image Generation)")
    print("-" * 40)
    download_stable_diffusion()
    print()

    print("=" * 60)
    print("  All models downloaded! You can now run the app offline.")
    print("  Start with: streamlit run app.py")
    print("=" * 60)