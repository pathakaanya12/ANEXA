<h1 align="center">
  <img src="docs/icon.svg" alt="" width="72" height="72" align="absmiddle" />
  ANEXA
</h1>

<p align="center">
  <strong>Offline AI worksheet &amp; synthetic data generator</strong><br />
  TinyLlama text · optional Stable Diffusion images · private Streamlit stack
</p>

<p align="center">
  <a href="https://github.com/pathakaanya12/ANEXA"><img src="https://img.shields.io/badge/repo-ANEXA-111111?style=flat-square" alt="Repo" /></a>
  <a href="https://streamlit.io/"><img src="https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" /></a>
  <a href="https://github.com/ggerganov/llama.cpp"><img src="https://img.shields.io/badge/text-TinyLlama%20%2B%20llama.cpp-111111?style=flat-square" alt="TinyLlama" /></a>
  <a href="https://huggingface.co/docs/diffusers"><img src="https://img.shields.io/badge/images-Stable%20Diffusion%201.5-E65100?style=flat-square" alt="SD" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/runtime-PyTorch%20CUDA-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2ea44f?style=flat-square" alt="MIT License" /></a>
</p>

<p align="center">
  <a href="#overview"><img src="https://img.shields.io/badge/Overview-111111?style=for-the-badge" alt="Overview" /></a>
  <a href="#screenshots"><img src="https://img.shields.io/badge/Screenshots-212121?style=for-the-badge" alt="Screenshots" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Quick%20start-111111?style=for-the-badge" alt="Quick start" /></a>
  <a href="#workshop"><img src="https://img.shields.io/badge/Workshop-111111?style=for-the-badge" alt="Workshop" /></a>
  <a href="#architecture"><img src="https://img.shields.io/badge/Architecture-212121?style=for-the-badge" alt="Architecture" /></a>
  <a href="#stack"><img src="https://img.shields.io/badge/Stack-111111?style=for-the-badge" alt="Stack" /></a>
  <a href="#license"><img src="https://img.shields.io/badge/License-2ea44f?style=for-the-badge" alt="License" /></a>
</p>

## Overview

ANEXA is a **local-first** offline worksheet studio. Give it a topic, PDF, or image, generate summary / Q&A / MCQ / complete datasets, and optionally add related images — without sending content to a cloud LLM SaaS.

It is designed for demos, teaching prototypes, and on-device experimentation: Streamlit landing + workshop UI, TinyLlama via llama.cpp, optional Stable Diffusion 1.5, all running on `localhost`.

| Capability | What you get |
|---|---|
| **Landing + workshop** | Anthracite landing page → Streamlit workshop |
| **Text worksheets** | Summary, Q&A, MCQ, or complete dataset sets |
| **Input sources** | Plain text, PDF (pdfplumber + OCR), or image OCR |
| **Local LLM** | TinyLlama 1.1B GGUF via `llama-completion` / `llama-cli` (or `llama-cpp-python`) |
| **Optional images** | Local Stable Diffusion 1.5 (best on NVIDIA CUDA GPU) |
| **Exports** | TXT, JSON, CSV (Q&A / MCQ) |

### Why local-first

- Topics, PDFs, and generated worksheets never leave your machine by default.
- No third-party LLM API key required for the core pipeline.
- Works offline after models are downloaded once (`download_model.py`).

## Screenshots

<table>
  <tr>
    <td width="100%" valign="top">
      <img src="docs/screenshots/landing.jpg" alt="Home page" />
      <p align="center"><sub>Home page</sub></p>
    </td>
  </tr>
  <tr>
    <td width="100%" valign="top">
      <img src="docs/screenshots/workshop.png" alt="Workshop" />
      <p align="center"><sub>Workshop</sub></p>
    </td>
  </tr>
</table>

## Quick start

**Requirements**

| Tool | Notes |
|---|---|
| [Python 3.10+](https://www.python.org/downloads/) | App + models (3.11–3.13 fine) |
| Windows | Commands below are PowerShell-oriented |
| Git | To clone the repository |
| Disk | ~6 GB for TinyLlama + SD 1.5 |
| GPU (optional) | NVIDIA CUDA speeds SD; text works on CPU |
| [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) | Image / scanned-PDF text |
| [Poppler](https://github.com/oschwartz10612/poppler-windows/releases) | `bin` on `PATH` for scanned-PDF OCR |
| llama.cpp binaries | Place under `bin/llama.cpp/` (`llama-completion.exe` or `llama-cli.exe`) |

### Clone

```bash
git clone https://github.com/pathakaanya12/ANEXA.git
cd ANEXA
```

### One-shot setup (Windows)

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt

# CUDA torch recommended for images (RTX / NVIDIA)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install "diffusers>=0.30" "transformers>=4.44" accelerate safetensors

python download_model.py
# also put llama.cpp Windows binaries into bin/llama.cpp/
```

### Run

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

| Service | URL |
|---|---|
| App | http://localhost:8501 |

### First workshop session

1. Open http://localhost:8501  
2. Click **Open workshop** on the landing page  
3. Pick **Text**, **PDF**, or **Image**, confirm the topic  
4. Choose **Summary** / **Q&A** / **MCQ** / **Complete Dataset**, generate, then download  

## Workshop

| Module | What it does |
|---|---|
| **Input source** | Type a topic, upload a PDF, or OCR an image |
| **Dataset format** | Summary, Q&A, MCQ, or a complete multi-section set |
| **Batch sets** | Generate 1–10 worksheet packs in one run |
| **Related images** | Optional local SD 1.5 when the model is ready |
| **Status strip** | Shows TinyLlama + Stable Diffusion readiness before Generate |
| **Exports** | TXT / JSON / CSV for Q&A and MCQ |

Landing includes an interactive Anthracite glyph hero. Scroll to meet, then apart.

## Architecture

ANEXA is a **local-first**, single-process Streamlit app: landing HTML + workshop UI call processors and generators on the same machine. Models live under `models/` (gitignored). No cloud LLM is required for the core path.

### High-level system

```mermaid
flowchart TB
  subgraph UI["Streamlit on localhost:8501"]
    Landing[Landing page<br/>Anthracite hero]
    Workshop[Workshop<br/>source + format + generate]
    Output[Output<br/>preview + downloads]
    Landing -->|Open workshop| Workshop
    Workshop -->|Generate| Output
    Output -->|Back / Home| Workshop
  end

  subgraph Core["Processors + generators on device"]
    P[processors<br/>text / PDF / OCR]
    G[generators<br/>ai / dataset / image]
    TL[TinyLlama GGUF<br/>llama.cpp CLI]
    SD[Stable Diffusion 1.5<br/>torch + diffusers]
  end

  User([User]) --> Landing
  Workshop --> P
  P -->|topic text| G
  G --> TL
  G --> SD
  TL --> Output
  SD --> Output
```

### Layer responsibilities

| Layer | Role |
|---|---|
| **UI (`app.py` + `assets/`)** | Landing iframe + workshop forms, status, downloads |
| **Processors (`processors/`)** | Clean text, extract PDF, OCR images |
| **Text gen (`generators/ai_generator.py`)** | TinyLlama via CLI or binding; template fallback if unavailable |
| **Images (`generators/image_generator.py`)** | Local SD 1.5 when torch/diffusers + `models/sd15` are ready |
| **Models** | `models/tinyllama/`, `models/sd15/` via `download_model.py` (gitignored) |

### Generation pipeline

```mermaid
flowchart TD
  A[Text / PDF / Image] --> B{Source type}
  B -->|Text| C[clean_text]
  B -->|PDF| D[pdf_processor + OCR if needed]
  B -->|Image| E[image_processor OCR]
  C --> F[Confirm topic]
  D --> F
  E --> F
  F --> G{Dataset format}
  G --> H[ai_generator]
  H -->|ready| I[TinyLlama via llama.cpp CLI]
  H -->|not ready| J[dataset_generator template]
  F -.->|optional| K[image_generator]
  K --> L["models/sd15 via torch + diffusers"]
  I --> M[Worksheet output]
  J --> M
  L --> M
  M --> N[TXT / JSON / CSV download]
```

### Trust boundary

- Topics, uploads, and generated worksheets stay on the machine that runs Streamlit.
- `.venv` / `venv/`, `models/`, `bin/llama.cpp/`, and `outputs/` are gitignored.

## Project layout

```
ANEXA/
├── app.py                 # Streamlit entry: landing, workshop, output
├── download_model.py      # One-time TinyLlama + SD 1.5 download
├── requirements.txt
├── assets/
│   ├── landing_studio.html
│   └── anexa-pixel-*.svg / .jpg
├── docs/
│   ├── icon.svg           # Brand mark (README)
│   └── screenshots/       # README gallery
├── generators/
│   ├── ai_generator.py    # TinyLlama (CLI or binding) + fallback
│   ├── dataset_generator.py
│   └── image_generator.py # Local SD 1.5
├── processors/
│   ├── text_processor.py
│   ├── pdf_processor.py
│   └── image_processor.py
├── bin/llama.cpp/         # llama.cpp Windows binaries (gitignored)
├── models/                # Weights from download_model.py (gitignored)
├── LICENSE                # MIT
└── README.md
```

## Stack

| Layer | Tech |
|---|---|
| UI | [Streamlit](https://streamlit.io/) + Anthracite landing HTML |
| Text LLM | TinyLlama 1.1B GGUF via [llama.cpp](https://github.com/ggerganov/llama.cpp) CLI |
| Images | [Diffusers](https://huggingface.co/docs/diffusers) Stable Diffusion 1.5 |
| Runtime | [PyTorch](https://pytorch.org/) (CUDA 12.4 recommended for SD) |
| PDF / OCR | pdfplumber, pdf2image, pytesseract |

### NVIDIA GPU & Stable Diffusion

Text generation already runs on **CPU via llama.cpp**. Related images jump in quality/speed on an **NVIDIA CUDA GPU**.

| Engine | Hardware | Notes |
|---|---|---|
| **TinyLlama (CLI)** | Any CPU | Core worksheets; needs `bin/llama.cpp` + GGUF |
| **Stable Diffusion 1.5** | **NVIDIA GPU + CUDA** | Optional related images; needs torch CUDA + `diffusers` + `models/sd15` |
| **SD on CPU** | Any CPU | Possible but slow |

**Recommended GPU path**

1. Install drivers + CUDA [PyTorch](https://pytorch.org/) (`cu124` wheel).
2. `pip install diffusers transformers accelerate safetensors`
3. `python download_model.py` (or reuse HF cache into `models/sd15`)
4. Confirm workshop status shows Stable Diffusion ready

> Without CUDA / SD weights, worksheet text still works; image checkbox stays unavailable.

## Troubleshooting

| Symptom | Likely fix |
|---|---|
| App won't open on `:8501` | `.\venv\Scripts\python.exe -m streamlit run app.py` |
| TinyLlama not ready | Download GGUF via `download_model.py`; place `llama-completion.exe` under `bin/llama.cpp/` |
| SD missing / images disabled | Install CUDA torch + diffusers; run SD step of `download_model.py` |
| PDF / image text empty | Install Tesseract + Poppler; check PATH |
| Upload icon text looks wrong | Hard-refresh; Material icon font is restored in app CSS |

## Privacy notes

- Default path keeps prompts, uploads, and outputs on-device.
- Do not commit `venv/`, `models/`, or `outputs/`.

## License

This project is licensed under the [MIT License](LICENSE).

```
MIT License

Copyright (c) 2026 Aanya Pathak

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction...

Full terms: see the LICENSE file in this repository.
```
