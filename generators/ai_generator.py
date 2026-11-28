import os
import re
import subprocess
import tempfile
import threading
from functools import lru_cache
from pathlib import Path

try:
    from llama_cpp import Llama

    LLAMA_AVAILABLE = True
except ImportError:
    Llama = None
    LLAMA_AVAILABLE = False

from generators.dataset_generator import generate_dataset

_llm_lock = threading.Lock()
_ROOT = Path(__file__).resolve().parent.parent
_MODEL_PATH = _ROOT / "models" / "tinyllama" / "tinyllama.gguf"


def _find_llama_cli():
    """Prefer llama-completion.exe (clean), then llama-cli.exe."""
    candidates = []
    cpp = _ROOT / "bin" / "llama.cpp"
    if cpp.is_dir():
        candidates.extend(sorted(cpp.rglob("llama-completion.exe")))
        candidates.extend(sorted(cpp.rglob("llama-cli.exe")))
    candidates.extend(
        [
            _ROOT / "bin" / "llama-completion.exe",
            _ROOT / "bin" / "llama-cli.exe",
        ]
    )
    for c in candidates:
        if c.is_file():
            return c
    which = os.environ.get("PATH", "")
    for name in ("llama-completion.exe", "llama-cli.exe"):
        for folder in which.split(os.pathsep):
            p = Path(folder) / name
            if p.is_file():
                return p
    return None


def model_file_exists():
    return _MODEL_PATH.is_file() and _MODEL_PATH.stat().st_size > 1_000_000


def llm_backend():
    """Return 'python' | 'cli' | None."""
    if LLAMA_AVAILABLE and model_file_exists():
        return "python"
    if _find_llama_cli() and model_file_exists():
        return "cli"
    return None


def llm_status():
    """Human-readable status for the workshop UI."""
    backend = llm_backend()
    cli = _find_llama_cli()
    if backend == "python":
        return "ready", "Local TinyLlama ready (llama-cpp-python)."
    if backend == "cli":
        return "ready", f"Local TinyLlama ready ({cli.name})."
    if not model_file_exists():
        return "missing_model", (
            "TinyLlama model missing. Run: python download_model.py "
            "(downloads ~670 MB once into models/tinyllama/)."
        )
    if cli is None:
        return "missing_runtime", (
            "llama.cpp binary missing. Expected "
            "bin/llama.cpp/llama-completion.exe (or llama-cli.exe)."
        )
    return "missing_runtime", "Local LLM runtime is not available."


@lru_cache(maxsize=1)
def get_llm():
    if not LLAMA_AVAILABLE:
        raise RuntimeError("llama-cpp-python is not installed")
    if not model_file_exists():
        raise RuntimeError(f"Model not found at {_MODEL_PATH}")
    return Llama(
        model_path=str(_MODEL_PATH),
        n_ctx=2048,
        verbose=False,
    )


PROMPTS = {
    "Summary": (
        "Write a detailed summary about the following topic in 2-3 paragraphs.\n\n"
        "Topic: {topic}\n\n"
        "Summary:\n"
    ),
    "Q&A": (
        "Generate 5 question-and-answer pairs about the following topic. "
        "Format each pair as 'Q: ... A: ...'.\n\n"
        "Topic: {topic}\n\n"
        "Q&A:\n\n"
        "Q1: What is {topic}?\n"
        "A1:"
    ),
    "MCQ": (
        "Generate 5 multiple choice questions about the following topic. "
        "Each question should have 4 options (A, B, C, D) and indicate the correct answer.\n\n"
        "Topic: {topic}\n\n"
        "MCQs:\n\n"
        "Q1. What is the primary purpose of {topic}?\n"
        "A."
    ),
    "Complete Dataset": (
        "Create a complete educational dataset about the following topic.\n"
        "Include ALL of these sections:\n"
        "1. SUMMARY (2-3 detailed paragraphs)\n"
        "2. Q&A (5 question-answer pairs)\n"
        "3. MCQ (5 multiple choice questions with 4 options each and correct answers)\n\n"
        "Topic: {topic}\n\n"
        "--- SUMMARY ---\n"
    ),
}

MAX_TOKENS = {
    "Summary": 512,
    "Q&A": 600,
    "MCQ": 600,
    "Complete Dataset": 1024,
}


def _clean_cli_text(text):
    text = re.sub(r"\[end of text\]", "", text or "", flags=re.I)
    # Drop llama.cpp banner / command help if it leaked into stdout
    lines = text.splitlines()
    keep = []
    skipping = False
    for ln in lines:
        low = ln.lower()
        if "loading model" in low or ln.strip().startswith("build") and ":" in ln:
            skipping = True
            continue
        if skipping and (
            low.startswith("available commands")
            or low.startswith("▄")
            or "████" in ln
            or low.startswith("modalities")
            or low.startswith("ftype")
            or low.startswith("model ")
        ):
            continue
        if skipping and ln.strip() == "":
            continue
        skipping = False
        if low.startswith("llama_") or "ggml_" in low:
            continue
        keep.append(ln)
    return "\n".join(keep).strip()


def _run_llama_cli(prompt, max_tokens):
    cli = _find_llama_cli()
    if not cli:
        raise RuntimeError("llama-cli.exe not found")
    with tempfile.NamedTemporaryFile(
        "w", suffix=".txt", delete=False, encoding="utf-8"
    ) as tf:
        tf.write(prompt)
        prompt_path = tf.name
    cmd = [
        str(cli),
        "-m",
        str(_MODEL_PATH),
        "-f",
        prompt_path,
        "-n",
        str(max_tokens),
        "--temp",
        "0.7",
        "--top-p",
        "0.9",
        "--no-display-prompt",
        "-no-cnv",  # non-interactive completion → text on stdout
    ]
    creation = 0
    if os.name == "nt":
        creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            cwd=str(cli.parent),
            creationflags=creation,
        )
    finally:
        try:
            os.unlink(prompt_path)
        except OSError:
            pass
    out = _clean_cli_text(proc.stdout or "")
    if not out:
        out = _clean_cli_text(proc.stderr or "")
    if proc.returncode != 0 and not out:
        raise RuntimeError(
            f"llama-cli failed ({proc.returncode}): {(proc.stderr or '')[-500:]}"
        )
    if not out:
        raise RuntimeError("llama-cli returned empty output")
    return out


def _generate_once(topic, dataset_type):
    prompt_template = PROMPTS.get(dataset_type, PROMPTS["Summary"])
    prompt = prompt_template.format(topic=topic)
    max_tokens = MAX_TOKENS.get(dataset_type, 512)

    backend = llm_backend()
    if backend == "python":
        stop_words = ["User:", "---END---", "\n\n\n\n"]
        if dataset_type == "Q&A":
            stop_words.extend(["Q6:", "Q6.", "\nQ6", "\n6."])
        elif dataset_type == "MCQ":
            stop_words.extend(["Q6.", "Q6:", "\nQ6", "\n6."])
        with _llm_lock:
            llm = get_llm()
            output = llm(
                prompt,
                max_tokens=max_tokens,
                temperature=0.7,
                top_p=0.9,
                stop=stop_words,
            )
        raw_text = output["choices"][0]["text"].strip()
    elif backend == "cli":
        with _llm_lock:
            raw_text = _run_llama_cli(prompt, max_tokens)
    else:
        return generate_dataset(topic, 1, dataset_type)[0]

    if dataset_type == "Q&A":
        return f"Q1: What is {topic}?\nA1: {raw_text}"
    if dataset_type == "MCQ":
        return f"Q1. What is the primary purpose of {topic}?\nA. {raw_text}"
    return raw_text


def generate_ai_content(topic, dataset_type):
    """Generate AI content for the given topic and dataset type.

    For 'Complete Dataset', generates each section independently so that
    the assembled output always has clean --- HEADER --- delimiters that the
    parser in app.py can reliably split on.
    """
    if dataset_type == "Complete Dataset":
        summary = generate_ai_content(topic, "Summary")
        qa = generate_ai_content(topic, "Q&A")
        mcq = generate_ai_content(topic, "MCQ")
        return (
            "--- SUMMARY ---\n\n"
            f"{summary}\n\n"
            "--- Q&A ---\n\n"
            f"{qa}\n\n"
            "--- MCQ ---\n\n"
            f"{mcq}"
        )

    try:
        return _generate_once(topic, dataset_type)
    except Exception:
        return generate_dataset(topic, 1, dataset_type)[0]
