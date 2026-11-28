import csv
import html
import io
import json
import re

from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from processors.pdf_processor import extract_text_from_pdf
from processors.text_processor import clean_text
from processors.image_processor import extract_text_from_image
from generators.ai_generator import generate_ai_content, llm_status

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LANDING_HTML_PATH = ASSETS_DIR / "landing_studio.html"
ANEXA_FAVICON = ASSETS_DIR / "anexa-pixel-a.jpg"
# Pixel "a" as data-URI img — Streamlit often strips inline <svg>
_ANEXA_PIXEL_SVG = (
    "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16' "
    "shape-rendering='crispEdges'%3E%3Cg fill='%23ffffff'%3E"
    "%3Crect x='4' y='3' width='7' height='1'/%3E"
    "%3Crect x='3' y='4' width='2' height='1'/%3E"
    "%3Crect x='9' y='4' width='3' height='1'/%3E"
    "%3Crect x='11' y='5' width='2' height='8'/%3E"
    "%3Crect x='2' y='5' width='2' height='1'/%3E"
    "%3Crect x='2' y='6' width='2' height='1'/%3E"
    "%3Crect x='2' y='7' width='2' height='1'/%3E"
    "%3Crect x='2' y='8' width='2' height='1'/%3E"
    "%3Crect x='3' y='9' width='2' height='1'/%3E"
    "%3Crect x='5' y='7' width='6' height='1'/%3E"
    "%3Crect x='4' y='8' width='2' height='1'/%3E"
    "%3Crect x='8' y='8' width='3' height='1'/%3E"
    "%3Crect x='4' y='10' width='7' height='1'/%3E"
    "%3Crect x='5' y='11' width='6' height='1'/%3E"
    "%3C/g%3E%3C/svg%3E"
)
ANEXA_PIXEL_MARK = (
    '<div class="mark" aria-hidden="true">'
    f'<img src="data:image/svg+xml,{_ANEXA_PIXEL_SVG}" width="16" height="16" alt="" />'
    "</div>"
)

# Image generation is optional — requires torch + diffusers (~2.5GB)
try:
    from generators.image_generator import (
        generate_dummy_image,
        IMAGE_GEN_AVAILABLE,
        image_gen_status,
        sd_model_exists,
    )
except ImportError:
    IMAGE_GEN_AVAILABLE = False
    generate_dummy_image = None

    def image_gen_status():
        return "missing_package", "Image generator module unavailable."

    def sd_model_exists():
        return False


# ---------------------------------------------------------------------------
# Design plan (frontend-design skill)
# Subject: ANEXA — local educational worksheet factory (summary / Q&A / MCQ)
# Audience: students & teachers who need study sets without cloud APIs
# Memorable move: full-bleed sample worksheet as the hero visual; brand is type
# Color: desk #1A2744 · paper #F4F6F9 · ink #121926 · lagoon #1A7A8C · stamp #D64545
# Type: Instrument Serif (display) + Schibsted Grotesk (UI)
# Avoided: cream/terracotta, purple SaaS, pine atelier redo, ALL-CAPS eyebrows,
#          identical card grids, Inter, emoji chrome
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

def parse_complete_dataset(output):
    """Split a Complete Dataset string into (summary, qa, mcq) parts."""
    header_re = re.compile(
        r'---\s*(SUMMARY|Q\s*&\s*A|MCQS?)\b[^-]*---',
        re.IGNORECASE,
    )
    matches = list(header_re.finditer(output))
    sections = {}
    for i, m in enumerate(matches):
        label = re.sub(r'\s+', '', m.group(1)).upper()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(output)
        sections[label] = output[start:end].strip()

    summary = sections.get("SUMMARY", "")
    qa = sections.get("Q&A", "")
    mcq = sections.get("MCQ", sections.get("MCQS", ""))

    if not summary and not qa and not mcq:
        summary = output.strip()

    return summary, qa, mcq


def parse_qa_pairs(text):
    """Return list of (question, answer) tuples from Q&A text."""
    pairs = []
    blocks = re.split(r'\n(?=Q\d+[\.:]\s)', text)
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        qa_split = re.split(r'\bA\d+[\.:]\s', block, maxsplit=1, flags=re.IGNORECASE)
        q_raw = re.sub(r'^Q\d+[\.:]\s*', '', qa_split[0], flags=re.IGNORECASE).strip()
        a_raw = qa_split[1].strip() if len(qa_split) > 1 else ""
        if q_raw:
            pairs.append((q_raw, a_raw))
    return pairs


def parse_mcq_questions(text):
    """Return list of {question, options{A-D}, correct} dicts from MCQ text."""
    questions = []
    blocks = re.split(r'\n(?=Q\d+[\.:]\s)', text)
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        lines = block.splitlines()
        q_lines, options, correct = [], {"A": "", "B": "", "C": "", "D": ""}, ""
        for line in lines:
            s = line.strip()
            if not s:
                continue
            opt = re.match(r'^([A-D])\s*[:\.\)]\s*(.+)$', s, re.IGNORECASE)
            ans = re.search(r'\b(?:Correct\s+Answer|Answer|Correct|Key)[:\.]?\s*([A-D])\b', s, re.IGNORECASE)
            if opt:
                options[opt.group(1).upper()] = opt.group(2).strip()
            elif ans:
                correct = ans.group(1).upper()
            else:
                q_lines.append(s)
        q_text = re.sub(r'^Q\d+[\.:]\s*', '', " ".join(q_lines), flags=re.IGNORECASE).strip()
        if q_text:
            questions.append({"question": q_text, "options": options, "correct": correct})
    return questions


def convert_qa_to_csv(topic, text):
    records = parse_qa_pairs(text)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Topic", "Question Number", "Question", "Answer"])
    for idx, (q, a) in enumerate(records, 1):
        w.writerow([topic, idx, q, a])
    return buf.getvalue()


def convert_mcq_to_csv(topic, text):
    records = parse_mcq_questions(text)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Topic", "Question Number", "Question",
                "Option A", "Option B", "Option C", "Option D", "Correct Answer"])
    for idx, r in enumerate(records, 1):
        w.writerow([topic, idx, r["question"],
                    r["options"]["A"], r["options"]["B"],
                    r["options"]["C"], r["options"]["D"], r["correct"]])
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Render helpers
# ---------------------------------------------------------------------------

def _render_html(html_str):
    try:
        st.html(html_str)
    except AttributeError:
        st.markdown(html_str, unsafe_allow_html=True)


def render_summary(summary_text):
    if not summary_text:
        st.info("No summary content found.")
        return
    paragraphs = [p.strip() for p in summary_text.split("\n\n") if p.strip()]
    inner = "".join(
        f'<p class="sum-p">{html.escape(p).replace(chr(10), "<br>")}</p>'
        for p in paragraphs
    )
    _render_html(f'<div class="sum-block">{inner}</div>')


def render_qa(qa_text):
    if not qa_text:
        st.info("No Q&A content found.")
        return
    pairs = parse_qa_pairs(qa_text)
    if not pairs:
        st.code(qa_text, language=None)
        return

    items = []
    for i, (q, a) in enumerate(pairs, 1):
        q_e = html.escape(q)
        a_e = html.escape(a).replace("\n", "<br>") if a else "<em class='muted-em'>-</em>"
        items.append(
            f'<article class="qa-item">'
            f'<div class="qa-index">{i}</div>'
            f'<div class="qa-body">'
            f'<p class="qa-q">{q_e}</p>'
            f'<div class="qa-a"><span class="qa-label">Answer</span>{a_e}</div>'
            f'</div></article>'
        )
    _render_html(f'<div class="qa-list">{"".join(items)}</div>')


def render_mcq(mcq_text):
    if not mcq_text:
        st.info("No MCQ content found.")
        return
    questions = parse_mcq_questions(mcq_text)
    if not questions:
        st.code(mcq_text, language=None)
        return

    cards = []
    for i, item in enumerate(questions, 1):
        q_e = html.escape(item["question"])
        correct = item["correct"].upper()

        opts = ""
        for letter in ("A", "B", "C", "D"):
            val = item["options"].get(letter, "")
            if not val:
                continue
            is_correct = letter == correct
            cls = "mcq-opt is-correct" if is_correct else "mcq-opt"
            tick = '<span class="mcq-tick">Correct</span>' if is_correct else ""
            opts += (
                f'<div class="{cls}">'
                f'<span class="mcq-letter mcq-letter--{letter}">{letter}</span>'
                f'<span class="mcq-text">{html.escape(val)}</span>'
                f'{tick}</div>'
            )

        badge = f'<div class="mcq-key">Key: {correct}</div>' if correct else ""

        cards.append(
            f'<article class="mcq-item">'
            f'<div class="mcq-head"><span class="mcq-num">Question {i}</span></div>'
            f'<p class="mcq-q">{q_e}</p>'
            f'{opts}{badge}</article>'
        )
    _render_html(f'<div class="mcq-list">{"".join(cards)}</div>')


def inject_styles(mode="landing"):
    wide = "1180px" if mode == "landing" else "100%"
    if mode == "landing":
        app_bg = """
  background: #0b0b0d !important;
  color: #f4f4f5;
"""
        stamp = "#ff5a1f"
        stamp_deep = "#e04814"
        paper = "#141418"
        ink = "#f4f4f5"
        line = "#2a2a31"
        muted = "#8b8b96"
        pad_top, pad_bot = "1.1rem", "3rem"
        app_extra = ""
    else:
        # Workshop / output — same Anthracite system as landing
        app_bg = """
  background: #04040e !important;
  color: #ffffff;
"""
        stamp = "#0000ff"
        stamp_deep = "#0000cc"
        paper = "#080814"
        ink = "#ffffff"
        line = "rgba(255,255,255,0.14)"
        muted = "rgba(255,255,255,0.62)"
        pad_top, pad_bot = "0.75rem", "1.5rem"
        app_extra = r"""
#MainMenu, footer, header[data-testid="stHeader"],
[data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], #stDecoration {
  display: none !important;
  visibility: hidden !important;
}
.stApp, [data-testid="stAppViewContainer"], .main {
  background: #04040e !important;
}
.block-container {
  max-width: 100% !important;
  width: 100% !important;
  padding-left: clamp(28px, 4vw, 56px) !important;
  padding-right: clamp(28px, 4vw, 56px) !important;
  min-height: 100vh !important;
}
section.main > div,
[data-testid="stMainBlockContainer"] {
  max-width: 100% !important;
  width: 100% !important;
}
.app-bar .name { display: none !important; }
.app-bar .mark {
  width: 36px;
  height: 36px;
  flex: 0 0 auto;
  background: #0000ff !important;
}
.app-bar .mark img {
  width: 78%;
  height: 78%;
  display: block;
  image-rendering: pixelated;
  image-rendering: crisp-edges;
}
.ws-hero {
  margin: 0 0 1.35rem;
  padding: 0 0 1.15rem;
  border-bottom: 1px solid rgba(255,255,255,0.14);
}
.ws-hero h1 {
  font-family: var(--font-display) !important;
  font-size: clamp(2rem, 3.6vw, 2.85rem) !important;
  font-weight: 400 !important;
  line-height: 1.05 !important;
  letter-spacing: -0.025em !important;
  margin: 0 0 .55rem !important;
  color: #fff !important;
  max-width: 18ch;
}
.ws-hero h1 mark {
  background: linear-gradient(#0000ff, #0000ff) 0 .18em / 100% .94em no-repeat;
  color: #fff;
  padding: 0 .04em;
}
.ws-hero p {
  margin: 0 !important;
  max-width: 36rem;
  color: rgba(255,255,255,0.72) !important;
  font-size: clamp(15px, 1.2vw, 17px) !important;
  line-height: 1.5 !important;
  font-family: var(--font-body) !important;
}
label, [data-testid="stWidgetLabel"] p {
  font-family: var(--font-mono) !important;
  font-size: .68rem !important;
  letter-spacing: .08em !important;
  text-transform: uppercase !important;
  font-weight: 500 !important;
  color: rgba(255,255,255,0.55) !important;
}
.stButton > button,
.stButton > button[kind="primary"],
button[data-testid="baseButton-primary"],
button[kind="primary"],
.stButton > button[kind="secondary"],
button[data-testid="baseButton-secondary"],
button[kind="secondary"],
.stDownloadButton > button {
  background: transparent !important;
  background-color: transparent !important;
  color: #fff !important;
  border: 1px solid rgba(255,255,255,0.7) !important;
  border-radius: 0 !important;
  padding: .7rem 1.35rem !important;
  font-family: var(--font-mono) !important;
  letter-spacing: 0.06em !important;
  text-transform: uppercase !important;
  font-size: .72rem !important;
  font-weight: 500 !important;
  box-shadow: none !important;
}
.stButton > button:hover,
.stButton > button[kind="primary"]:hover,
button[data-testid="baseButton-primary"]:hover,
.stButton > button[kind="secondary"]:hover,
.stDownloadButton > button:hover {
  background: #fff !important;
  background-color: #fff !important;
  color: #04040e !important;
  border-color: #fff !important;
  transform: none !important;
}
.stSelectbox div[data-baseweb="select"] > div,
.stSelectbox div[data-baseweb="select"],
.stNumberInput input,
.stTextArea textarea,
.stTextInput input {
  background: #080814 !important;
  border: 1px solid rgba(255,255,255,0.18) !important;
  border-radius: 0 !important;
  color: #fff !important;
  min-height: 2.55rem !important;
  box-shadow: none !important;
}
.stTextArea textarea {
  min-height: min(42vh, 380px) !important;
  line-height: 1.5 !important;
}
div[data-testid="stHorizontalBlock"]:has(> div:nth-child(2):last-child) {
  align-items: stretch !important;
  gap: 1.25rem !important;
}
.panel-title {
  font-size: clamp(1.55rem, 2.4vw, 2rem) !important;
  margin-bottom: .35rem !important;
}
.panel-hint {
  font-size: .95rem !important;
  margin: 0 0 .9rem !important;
  color: rgba(255,255,255,0.62) !important;
}
div[data-testid="stHorizontalBlock"]:has(> div:nth-child(2):last-child) > div[data-testid="column"] {
  border: 1px solid rgba(255,255,255,0.14);
  padding: 1.15rem 1.2rem 1.35rem !important;
  background: #04040e;
  min-height: min(48vh, 440px);
}
.rule { margin: 1.1rem 0 1rem; }
div[data-testid="stCaptionContainer"] p,
.stCaption, [data-testid="stCaptionContainer"] {
  color: var(--muted) !important;
  font-size: .78rem !important;
  font-family: var(--font-mono) !important;
  letter-spacing: .04em;
}
.app-credit {
  margin-top: 1.6rem;
  padding-top: 1rem;
  border-top: 1px solid rgba(255,255,255,0.14);
  font-family: var(--font-mono) !important;
  font-size: .65rem;
  letter-spacing: .06em;
  text-transform: uppercase;
  color: rgba(255,255,255,0.45);
}
.app-credit a {
  color: rgba(255,255,255,0.7) !important;
  text-decoration: none !important;
  border-bottom: 1px solid rgba(255,255,255,0.28);
}
.app-credit a:hover { border-bottom-color: #0000ff; color: #fff !important; }
@media (max-height: 920px) {
  .block-container {
    max-width: 100% !important;
    padding-top: .45rem !important;
    padding-bottom: 1rem !important;
  }
  .app-bar { padding: .1rem 0 .55rem; margin-bottom: .55rem; }
  .app-bar .mark { width: 30px; height: 30px; }
  .ws-hero { margin-bottom: .85rem; padding-bottom: .75rem; }
  .ws-hero h1 { font-size: clamp(1.7rem, 3vw, 2.2rem) !important; }
  .ws-hero p { font-size: 14px !important; }
  .panel-title { font-size: 1.35rem !important; }
  .panel-hint { font-size: .85rem !important; margin-bottom: .55rem !important; }
  .stTextArea textarea { min-height: min(28vh, 220px) !important; }
  div[data-testid="stHorizontalBlock"]:has(> div:nth-child(2):last-child) > div[data-testid="column"] {
    padding: .85rem 1rem 1rem !important;
    min-height: 0;
  }
  .stButton > button, .stDownloadButton > button {
    padding: .55rem 1.1rem !important;
  }
  .app-credit { margin-top: 1rem; padding-top: .65rem; }
}
@media (min-width: 1100px) {
  .block-container { max-width: 100% !important; width: 100% !important; }
}
"""

    _render_html(
        f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600;700&family=Instrument+Serif:ital@0;1&family=Sometype+Mono:wght@400;500;600;700&display=swap');

:root {{
  --desk: #04040e;
  --desk-deep: #02020a;
  --paper: #04040e;
  --paper-bright: {paper};
  --ink: {ink};
  --ink-soft: rgba(255,255,255,0.78);
  --muted: {muted};
  --lagoon: #0000ff;
  --lagoon-deep: #4d4dff;
  --lagoon-wash: rgba(0,0,255,0.18);
  --stamp: {stamp};
  --stamp-deep: {stamp_deep};
  --line: {line};
  --ok: #4ade80;
  --font-display: 'Instrument Serif', Georgia, serif;
  --font-body: 'Figtree', system-ui, sans-serif;
  --font-mono: 'Sometype Mono', ui-monospace, monospace;
}}

html, body, [class*="css"], .stApp, .stMarkdown, p, label, span, div, button {{
  font-family: var(--font-body) !important;
}}
/* Keep Streamlit Material ligatures (e.g. file_uploader "upload" icon).
   [class*="css"] matches emotion classes and would otherwise force body text. */
span[data-testid="stIconMaterial"] {{
  font-family: "Material Symbols Rounded" !important;
  text-transform: none !important;
  letter-spacing: normal !important;
}}

.stApp {{
{app_bg}
}}

#MainMenu, footer, header[data-testid="stHeader"] {{ visibility: hidden; }}
[data-testid="stToolbar"] {{ display: none; }}
.block-container {{
  padding-top: {pad_top} !important;
  padding-bottom: {pad_bot} !important;
  max-width: {wide} !important;
}}

h1, h2, h3 {{
  font-family: var(--font-display) !important;
  color: var(--ink) !important;
  letter-spacing: -0.02em;
  font-weight: 400 !important;
}}

label, [data-testid="stWidgetLabel"] p {{
  color: var(--ink-soft) !important;
  font-size: .9rem !important;
  font-weight: 600 !important;
  letter-spacing: 0 !important;
  text-transform: none !important;
}}

.stSelectbox div[data-baseweb="select"],
.stNumberInput input,
.stTextArea textarea,
.stTextInput input {{
  background: var(--paper-bright) !important;
  color: var(--ink) !important;
  border: 1px solid var(--line) !important;
  border-radius: 0 !important;
  box-shadow: none !important;
}}
.stSelectbox div[data-baseweb="select"] span {{ color: var(--ink) !important; }}
.stTextArea textarea {{ min-height: 140px !important; line-height: 1.5 !important; }}

.stButton > button,
.stButton > button[kind="primary"],
button[data-testid="baseButton-primary"],
button[kind="primary"] {{
  background: transparent !important;
  background-color: transparent !important;
  color: #fff !important;
  border: 1px solid rgba(255,255,255,0.7) !important;
  border-radius: 0 !important;
  padding: .7rem 1.35rem !important;
  font-family: var(--font-mono) !important;
  letter-spacing: 0.06em !important;
  text-transform: uppercase !important;
  font-size: .72rem !important;
  font-weight: 500 !important;
  box-shadow: none !important;
  transition: background-color 150ms ease, color 150ms ease, border-color 150ms ease !important;
}}
.stButton > button:hover,
.stButton > button[kind="primary"]:hover,
button[data-testid="baseButton-primary"]:hover {{
  background: #fff !important;
  background-color: #fff !important;
  color: #04040e !important;
  border-color: #fff !important;
}}
@media (prefers-reduced-motion: no-preference) {{
  .stButton > button:hover,
  .stButton > button[kind="primary"]:hover,
  button[data-testid="baseButton-primary"]:hover {{
    transform: translateY(-1px);
  }}
}}
.stButton > button:focus-visible {{
  outline: 2px solid var(--lagoon) !important;
  outline-offset: 2px !important;
  transition: outline-offset 150ms ease !important;
}}
.stButton > button,
.stDownloadButton > button {{
  font-family: var(--font-mono) !important;
  letter-spacing: 0.06em !important;
  text-transform: uppercase !important;
  font-size: .72rem !important;
  border-radius: 0 !important;
}}
.stButton > button[kind="secondary"],
button[data-testid="baseButton-secondary"],
button[kind="secondary"] {{
  background: transparent !important;
  background-color: transparent !important;
  color: var(--ink) !important;
  border: 1px solid rgba(255,255,255,0.7) !important;
}}
.stButton > button[kind="secondary"]:hover {{
  background: #fff !important;
  border-color: #fff !important;
  color: #04040e !important;
}}
.stDownloadButton > button {{
  background: transparent !important;
  color: var(--ink) !important;
  border: 1px solid rgba(255,255,255,0.7) !important;
}}
.stDownloadButton > button:hover {{
  background: #fff !important;
  border-color: #fff !important;
  color: #04040e !important;
}}

[data-testid="stFileUploader"] section {{
  background: var(--paper-bright) !important;
  border: 1px dashed var(--line) !important;
  border-radius: 0 !important;
}}

div[data-baseweb="tab-list"] {{
  background: transparent !important;
  border-bottom: 1px solid var(--line) !important;
  gap: .2rem !important;
}}
div[data-baseweb="tab-list"] button {{
  color: var(--muted) !important;
  font-weight: 600 !important;
}}
div[data-baseweb="tab-list"] button[aria-selected="true"] {{
  color: var(--lagoon-deep) !important;
  border-bottom: 2px solid var(--lagoon) !important;
}}
div[data-baseweb="tab-panel"] {{
  background: transparent !important;
  border: none !important;
  padding-top: 1rem !important;
}}

/* ----- Landing ----- */
.lp-nav {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: .35rem 0 1.1rem;
}}
.lp-logo {{
  font-family: var(--font-display) !important;
  font-size: 1.85rem;
  color: var(--ink);
  line-height: 1;
}}
.lp-nav-note {{
  color: var(--muted);
  font-size: .88rem;
}}

.lp-hero {{
  display: grid;
  grid-template-columns: minmax(0, 1.05fr) minmax(0, 1fr);
  gap: 2.2rem;
  align-items: stretch;
  min-height: min(72vh, 640px);
  margin-bottom: .25rem;
}}
.lp-hero-copy {{
  display: flex;
  flex-direction: column;
  justify-content: center;
  padding: .4rem 0 1rem;
  opacity: 1;
}}
.lp-brand {{
  font-family: var(--font-display) !important;
  font-size: clamp(3.6rem, 8vw, 5.6rem);
  line-height: .92;
  color: var(--ink);
  margin: 0 0 .85rem;
  letter-spacing: -0.03em;
  position: relative;
  display: inline-block;
}}
.lp-brand::after {{
  content: "";
  display: block;
  width: 3.2rem;
  height: 3px;
  margin-top: .55rem;
  background: var(--lagoon);
  transform-origin: left center;
}}
.lp-headline {{
  font-family: var(--font-display) !important;
  font-size: clamp(1.45rem, 2.6vw, 1.85rem);
  line-height: 1.25;
  color: var(--desk);
  margin: 0 0 .75rem;
  max-width: 18ch;
}}
.lp-lede {{
  color: var(--ink-soft);
  font-size: 1.05rem;
  line-height: 1.55;
  margin: 0 0 1.4rem;
  max-width: 34ch;
}}
.lp-cta-hint {{
  color: var(--muted);
  font-size: .86rem;
  margin-top: .55rem;
}}

.lp-sheet {{
  background: var(--desk);
  color: #E8EEF7;
  border-radius: 2px;
  padding: 1.35rem 1.35rem 1.5rem;
  position: relative;
  overflow: hidden;
  box-shadow: 14px 18px 0 rgba(26,39,68,.14);
  min-height: 420px;
  opacity: 1;
}}
.lp-sheet::before {{
  content: "";
  position: absolute;
  inset: 0;
  background:
    linear-gradient(135deg, rgba(26,122,140,.28), transparent 42%),
    repeating-linear-gradient(
      0deg,
      transparent,
      transparent 27px,
      rgba(255,255,255,.045) 28px
    );
  pointer-events: none;
}}
.lp-sheet-inner {{ position: relative; z-index: 1; }}
.lp-sheet-kicker {{
  font-size: .82rem;
  color: #9BB0C9;
  margin-bottom: .85rem;
}}
.lp-sheet-title {{
  font-family: var(--font-display) !important;
  font-size: 1.55rem;
  margin: 0 0 1rem;
  color: #F4F7FB;
}}
.lp-sheet-block {{
  background: rgba(255,255,255,.06);
  border-left: 3px solid var(--lagoon);
  padding: .75rem .9rem;
  margin-bottom: .7rem;
}}
.lp-sheet-block p {{
  margin: 0 !important;
  color: #D7E0EC !important;
  font-size: .9rem !important;
  line-height: 1.55 !important;
}}
.lp-sheet-q {{
  font-size: .92rem;
  color: #F2F5FA;
  margin: .15rem 0 .35rem;
  font-weight: 600;
}}
.lp-sheet-a {{
  font-size: .86rem;
  color: #A9BBCF;
  margin: 0 0 .85rem;
}}
.lp-mcq-row {{
  display: flex;
  gap: .45rem;
  flex-wrap: wrap;
  margin-top: .35rem;
}}
.lp-mcq-row span {{
  border: 1px solid rgba(255,255,255,.18);
  padding: .28rem .55rem;
  font-size: .78rem;
  color: #C5D3E4;
  transition: background-color 180ms ease, border-color 180ms ease, color 180ms ease;
}}
.lp-mcq-row span.on {{
  border-color: var(--lagoon);
  background: rgba(26,122,140,.25);
  color: #E8F7FA;
}}
.lp-live {{
  display: inline-flex;
  align-items: center;
  gap: .4rem;
  font-size: .78rem;
  color: #9BB0C9;
  margin-bottom: .65rem;
}}
.lp-live-dot {{
  width: .45rem;
  height: .45rem;
  border-radius: 50%;
  background: var(--lagoon);
}}

.lp-section {{
  margin-top: 3.2rem;
  padding-top: 1.8rem;
  border-top: 1px solid var(--line);
}}
.lp-section h2 {{
  font-size: 2rem !important;
  margin: 0 0 .45rem !important;
}}
.lp-section-lede {{
  color: var(--muted);
  max-width: 38rem;
  margin: 0 0 1.5rem !important;
  line-height: 1.55;
}}
.lp-steps {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 1.25rem;
}}
.lp-step strong {{
  display: block;
  font-family: var(--font-display) !important;
  font-size: 1.35rem;
  font-weight: 400;
  color: var(--desk);
  margin-bottom: .35rem;
}}
.lp-step p {{
  margin: 0 !important;
  color: var(--ink-soft) !important;
  line-height: 1.5 !important;
  font-size: .95rem !important;
}}
.lp-outputs {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0;
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
}}
.lp-out {{
  padding: 1.2rem 1.1rem 1.3rem 0;
  border-right: 1px solid var(--line);
}}
.lp-out:last-child {{ border-right: none; padding-right: 0; }}
.lp-out h3 {{
  font-size: 1.45rem !important;
  margin: 0 0 .4rem !important;
}}
.lp-out p {{
  margin: 0 !important;
  color: var(--ink-soft) !important;
  line-height: 1.5 !important;
}}
.lp-offline {{
  margin-top: 2.4rem;
  background: var(--desk);
  color: #E8EEF7;
  padding: 1.6rem 1.5rem;
  display: grid;
  grid-template-columns: 1.4fr 1fr;
  gap: 1.2rem;
  align-items: center;
}}
.lp-offline h2 {{
  color: #F4F7FB !important;
  font-size: 1.7rem !important;
  margin: 0 0 .4rem !important;
}}
.lp-offline p {{
  margin: 0 !important;
  color: #B7C6D8 !important;
  line-height: 1.55 !important;
}}

/* App chrome — Anthracite workshop */
.app-bar {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  padding: .35rem 0 1.1rem;
  margin-bottom: 1.4rem;
  border-bottom: 1px solid var(--line);
}}
.app-bar .brand {{
  display: flex;
  align-items: center;
  gap: .65rem;
}}
.app-bar .mark {{
  width: 28px;
  height: 28px;
  display: grid;
  place-items: center;
  background: var(--stamp);
  color: #fff;
  line-height: 0;
  overflow: hidden;
}}
.app-bar .mark svg,
.app-bar .mark img {{
  width: 78%;
  height: 78%;
  display: block;
  image-rendering: pixelated;
}}
.app-bar .name {{
  font-family: var(--font-mono) !important;
  font-size: .72rem;
  letter-spacing: .1em;
  text-transform: uppercase;
  color: var(--ink);
}}
.app-bar .place {{
  font-family: var(--font-mono) !important;
  color: var(--muted);
  font-size: .68rem;
  letter-spacing: .1em;
  text-transform: uppercase;
}}
.panel-title {{
  font-family: var(--font-display) !important;
  font-size: 1.55rem;
  margin: 0 0 .35rem;
  color: var(--ink);
  font-weight: 400 !important;
}}
.panel-hint {{
  color: var(--muted) !important;
  font-size: .95rem !important;
  margin: 0 0 1.1rem !important;
  line-height: 1.45 !important;
}}
.rule {{
  height: 1px;
  background: var(--line);
  margin: 1.35rem 0 1.15rem;
  border: 0;
}}
.meta-strip {{
  display: flex;
  flex-wrap: wrap;
  gap: .75rem 1.4rem;
  padding: .9rem 0;
  margin: 0 0 1.2rem;
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
}}
.meta-k {{
  font-family: var(--font-mono) !important;
  font-size: .68rem;
  letter-spacing: .08em;
  text-transform: uppercase;
  color: var(--muted);
}}
.meta-v {{
  font-family: var(--font-display) !important;
  font-size: 1.15rem;
  color: var(--ink);
}}
.set-head {{
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  margin: 1.3rem 0 .8rem;
  padding-bottom: .45rem;
  border-bottom: 1px solid var(--line);
}}
.set-head h2 {{ margin: 0 !important; font-size: 1.4rem !important; }}
.set-tag {{
  font-family: var(--font-mono) !important;
  color: #fff;
  background: var(--stamp);
  padding: .25rem .55rem;
  font-size: .68rem;
  letter-spacing: .06em;
  text-transform: uppercase;
}}
.export-label {{
  font-family: var(--font-mono) !important;
  color: var(--muted) !important;
  font-size: .68rem !important;
  letter-spacing: .08em !important;
  text-transform: uppercase !important;
  font-weight: 500 !important;
  margin: 1rem 0 .4rem !important;
}}

.sum-block {{
  background: var(--paper-bright);
  border: 1px solid var(--line);
  border-left: 3px solid var(--lagoon);
  padding: 1.1rem 1.2rem;
}}
.sum-p {{
  margin: 0 0 .8rem 0 !important;
  line-height: 1.75 !important;
  color: var(--ink) !important;
}}
.sum-p:last-child {{ margin-bottom: 0 !important; }}

.qa-list {{ display: flex; flex-direction: column; gap: .2rem; }}
.qa-item {{
  display: grid;
  grid-template-columns: 2rem 1fr;
  gap: .8rem;
  padding: .95rem 0;
  border-bottom: 1px solid var(--line);
}}
.qa-index {{
  font-family: var(--font-display) !important;
  font-size: 1.25rem;
  color: var(--lagoon);
}}
.qa-q {{
  margin: 0 0 .45rem 0 !important;
  font-weight: 600 !important;
  color: var(--ink) !important;
}}
.qa-a {{
  background: var(--lagoon-wash);
  padding: .65rem .8rem;
  font-size: .92rem;
  color: var(--ink-soft);
  line-height: 1.55;
}}
.qa-label {{
  display: block;
  font-size: .78rem;
  font-weight: 700;
  color: var(--lagoon-deep);
  margin-bottom: .2rem;
}}
.muted-em {{ color: #98A2B3; }}

.mcq-list {{ display: flex; flex-direction: column; }}
.mcq-item {{
  padding: 1rem 0 1.1rem;
  border-bottom: 1px solid var(--line);
}}
.mcq-num {{ font-size: .82rem; font-weight: 700; color: var(--lagoon); }}
.mcq-q {{
  margin: .3rem 0 .75rem 0 !important;
  font-weight: 600 !important;
  color: var(--ink) !important;
}}
.mcq-opt {{
  display: flex;
  align-items: center;
  gap: .7rem;
  padding: .5rem .65rem;
  margin-bottom: .35rem;
  border: 1px solid var(--line);
  background: var(--paper-bright);
}}
.mcq-letter {{
  width: 1.55rem;
  height: 1.55rem;
  flex: 0 0 auto;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-family: var(--font-mono) !important;
  font-size: .78rem;
  font-weight: 700;
  letter-spacing: 0;
  color: #fff !important;
  border-radius: 0;
}}
.mcq-letter--A {{ background: #0000ff; }}
.mcq-letter--B {{ background: #0ea5e9; }}
.mcq-letter--C {{ background: #8b5cf6; }}
.mcq-letter--D {{ background: #f59e0b; }}
.mcq-opt.is-correct {{
  border-color: #22c55e;
  background: rgba(34, 197, 94, 0.12);
}}
.mcq-opt.is-correct .mcq-letter {{
  background: #22c55e !important;
  box-shadow: 0 0 0 2px rgba(34, 197, 94, 0.35);
}}
.mcq-text {{ flex: 1; font-size: .92rem; color: #fff; }}
.mcq-tick {{ font-size: .75rem; font-weight: 700; color: #22c55e; }}
.mcq-key {{ margin-top: .4rem; font-size: .82rem; font-weight: 700; color: #22c55e; }}

/* ----- Accessible animation (tiered prefers-reduced-motion) ----- */
@keyframes fade-rise {{
  from {{ opacity: 0; transform: translateY(14px); }}
  to {{ opacity: 1; transform: translateY(0); }}
}}
@keyframes fade-only {{
  from {{ opacity: 0; }}
  to {{ opacity: 1; }}
}}
@keyframes underline-draw {{
  from {{ transform: scaleX(0); }}
  to {{ transform: scaleX(1); }}
}}
@keyframes soft-pulse {{
  0%, 100% {{ opacity: .55; }}
  50% {{ opacity: 1; }}
}}
@keyframes sheet-glow {{
  0%, 100% {{ box-shadow: 14px 18px 0 rgba(26,39,68,.14); }}
  50% {{ box-shadow: 14px 18px 0 rgba(26,122,140,.22); }}
}}

/* Positive opt-in: elaborate motion only when OS allows it */
@media (prefers-reduced-motion: no-preference) {{
  .anim-copy {{
    animation: fade-rise .75s cubic-bezier(.22, 1, .36, 1) both;
  }}
  .anim-sheet {{
    animation:
      fade-rise .85s cubic-bezier(.22, 1, .36, 1) .12s both,
      sheet-glow 4.5s ease-in-out 1s infinite;
  }}
  .lp-brand::after {{
    animation: underline-draw .55s cubic-bezier(.22, 1, .36, 1) .35s both;
  }}
  .lp-live-dot {{
    animation: soft-pulse 1.8s ease-in-out infinite;
  }}
  .anim-step {{
    animation: fade-rise .6s cubic-bezier(.22, 1, .36, 1) both;
  }}
  .anim-step:nth-child(2) {{ animation-delay: .08s; }}
  .anim-step:nth-child(3) {{ animation-delay: .16s; }}
  .anim-section {{
    animation: fade-rise .65s cubic-bezier(.22, 1, .36, 1) both;
  }}
  .lp-mcq-row span.on {{
    transition: background-color 180ms ease, border-color 180ms ease, color 180ms ease, transform 180ms ease;
  }}
}}

/* Global safety net + intentional Tier 2/3 overrides (not a kill switch) */
@media (prefers-reduced-motion: reduce) {{
  *,
  *::before,
  *::after {{
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
    scroll-behavior: auto !important;
  }}
  /* Tier 1 removed: no large translate / glow oscillation */
  .anim-sheet,
  .anim-copy,
  .anim-step,
  .anim-section {{
    transform: none !important;
    animation-name: fade-only !important;
    animation-duration: 150ms !important;
    animation-iteration-count: 1 !important;
  }}
  .lp-brand::after {{
    transform: scaleX(1) !important;
    animation: none !important;
  }}
  .lp-live-dot {{
    animation: none !important;
    opacity: 1 !important;
  }}
  /* Tier 3 kept: color / focus affordances */
  .stButton > button,
  .stButton > button[kind="primary"],
  button[data-testid="baseButton-primary"],
  .stDownloadButton > button,
  .lp-mcq-row span {{
    transition: background-color 150ms ease, border-color 150ms ease, color 150ms ease !important;
    transition-duration: 150ms !important;
    transform: none !important;
  }}
  .stButton > button:focus-visible {{
    transition: outline-offset 150ms ease !important;
    transition-duration: 150ms !important;
  }}
}}

@media (max-width: 860px) {{
  .lp-hero, .lp-steps, .lp-outputs, .lp-offline {{ grid-template-columns: 1fr; }}
  .lp-out {{ border-right: none; border-bottom: 1px solid var(--line); padding-right: 0; }}
  .lp-sheet {{ min-height: 0; }}
  .lp-brand {{ font-size: 3.2rem; }}
}}
{app_extra}
</style>
        """
    )


# ---------------------------------------------------------------------------
# Page config + session
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="ANEXA · Offline Synthetic Data",
    page_icon=str(ANEXA_FAVICON),
    layout="wide",
    initial_sidebar_state="collapsed",
)

for key, default in [
    ("page", "landing"),
    ("outputs", []),
    ("images", []),
    ("topic", ""),
    ("dataset_type", ""),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# Landing CTAs live inside the HTML page and navigate with ?go=workshop / ?go=landing
try:
    _go = st.query_params.get("go", "")
except Exception:
    _go = ""
if _go in {"workshop", "landing", "home"}:
    st.session_state["page"] = "home" if _go == "workshop" else "landing"
    try:
        st.query_params.clear()
    except Exception:
        pass
    st.rerun()


# ---------------------------------------------------------------------------
# Landing page — full-screen studio page (no Streamlit chrome / extra buttons)
# ---------------------------------------------------------------------------

if st.session_state["page"] == "landing":
    st.markdown(
        """
        <style>
          #MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"] { display: none !important; }
          .stApp { background: #04040e !important; }
          .block-container {
            padding: 0 !important;
            margin: 0 !important;
            max-width: 100% !important;
          }
          iframe { border: 0 !important; }
          /* Hide landing iframe scrollbar (Windows classic slider) */
          iframe,
          [data-testid="stIFrame"] iframe {
            scrollbar-width: none !important;
            -ms-overflow-style: none !important;
          }
          iframe::-webkit-scrollbar,
          [data-testid="stIFrame"] iframe::-webkit-scrollbar {
            width: 0 !important;
            height: 0 !important;
            display: none !important;
          }
          /* Full-bleed landing on laptop / desktop */
          .stApp, [data-testid="stAppViewContainer"],
          [data-testid="stMain"], .main {
            padding: 0 !important;
            margin: 0 !important;
            overflow: hidden !important;
          }
          [data-testid="stIFrame"],
          div[data-testid="stVerticalBlockBorderWrapper"] {
            width: 100% !important;
            max-width: 100% !important;
          }
          /* Landing iframe fills the screen (Streamlit height= attr is only a fallback) */
          [data-testid="stIFrame"]:has(iframe[height]),
          div.stElementContainer:has(iframe[height]:not([height="0"])) {
            position: fixed !important;
            inset: 0 !important;
            width: 100vw !important;
            height: 100vh !important;
            height: 100dvh !important;
            z-index: 40 !important;
            margin: 0 !important;
            padding: 0 !important;
          }
          div.stElementContainer:has(iframe[height]:not([height="0"])) iframe,
          [data-testid="stIFrame"] iframe {
            width: 100% !important;
            height: 100% !important;
            min-height: 100% !important;
          }
          /* Hide the off-screen nav proxy by Streamlit widget key */
          .st-key-anexa_nav_workshop,
          div[class*="st-key-anexa_nav_workshop"] {
            display: none !important;
            visibility: hidden !important;
            height: 0 !important;
            width: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
            overflow: hidden !important;
            position: absolute !important;
            left: -9999px !important;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )
    # Off-screen proxy — landing iframe CTAs click this (sandbox blocks parent.location)
    if st.button("Open workshop", key="anexa_nav_workshop"):
        st.session_state["page"] = "home"
        st.rerun()
    # Parent-doc CSS — markdown styles often lose to Streamlit emotion
    components.html(
        """
        <script>
        (function () {
          var doc = window.parent.document;
          if (!doc.getElementById('anexa-hide-nav-proxy')) {
            var s = doc.createElement('style');
            s.id = 'anexa-hide-nav-proxy';
            s.textContent = '.st-key-anexa_nav_workshop,.st-key-anexa_nav_workshop *{display:none!important;height:0!important;width:0!important;margin:0!important;padding:0!important;overflow:hidden!important;border:0!important;opacity:0!important;pointer-events:none!important;position:absolute!important;left:-9999px!important;}iframe,[data-testid="stIFrame"] iframe{scrollbar-width:none!important;-ms-overflow-style:none!important;}iframe::-webkit-scrollbar,[data-testid="stIFrame"] iframe::-webkit-scrollbar{width:0!important;height:0!important;display:none!important;}';
            doc.head.appendChild(s);
          }
          function fitLanding() {
            var h = window.parent.innerHeight || doc.documentElement.clientHeight || 800;
            var nodes = doc.querySelectorAll('iframe');
            for (var i = 0; i < nodes.length; i++) {
              var f = nodes[i];
              var attrH = parseInt(f.getAttribute('height') || '0', 10);
              if (attrH < 100) continue; // skip 0-height util iframes
              f.style.height = h + 'px';
              f.style.width = '100%';
              f.style.border = '0';
              var wrap = f.closest('[data-testid="stIFrame"]') || f.parentElement;
              if (wrap) {
                wrap.style.position = 'fixed';
                wrap.style.inset = '0';
                wrap.style.width = '100vw';
                wrap.style.height = h + 'px';
                wrap.style.zIndex = '40';
                wrap.style.margin = '0';
              }
            }
          }
          fitLanding();
          window.parent.addEventListener('resize', fitLanding);
          setTimeout(fitLanding, 50);
          setTimeout(fitLanding, 300);
        })();
        </script>
        """,
        height=0,
    )

    landing_html = LANDING_HTML_PATH.read_text(encoding="utf-8")
    # Embed original-style hand source so Streamlit srcdoc can sample it offline
    _hands = Path(__file__).resolve().parent / "assets" / "anthracite" / "footer-sample.webp"
    if _hands.exists():
        import base64 as _b64
        _data = _b64.b64encode(_hands.read_bytes()).decode("ascii")
        landing_html = landing_html.replace(
            "__HAND_SRC__",
            f"data:image/webp;base64,{_data}",
        )
    else:
        landing_html = landing_html.replace(
            "__HAND_SRC__",
            "https://anthracitestudio.be/_astro/footer-sample.CYEYLWPN_12vcqP.webp",
        )
    # Tall fallback; JS + CSS force 100vh on laptop/desktop.
    components.html(landing_html, height=900, scrolling=True)


# ---------------------------------------------------------------------------
# Workshop (generator)
# ---------------------------------------------------------------------------

elif st.session_state["page"] == "home":
    inject_styles("app")

    _render_html(
        """
        <div class="app-bar">
          <div class="brand">
            """
        + ANEXA_PIXEL_MARK
        + """
          </div>
          <div class="place">Workshop</div>
        </div>
        <div class="ws-hero">
          <h1>Turn sources into <mark>offline</mark> worksheets.</h1>
          <p>Build synthetic classroom sets from text, PDF or image, fully local on your machine.</p>
        </div>
        """
    )

    if st.button("← Landing", type="secondary"):
        st.session_state["page"] = "landing"
        st.rerun()

    left, right = st.columns(2, gap="large")

    with left:
        _render_html('<div class="panel-title">Generation setup</div>')
        _render_html('<p class="panel-hint">Shape the set before you generate.</p>')
        input_type = st.selectbox("Input source", ["Text", "PDF", "Image"])
        dataset_type = st.selectbox(
            "Dataset format",
            ["Summary", "Q&A", "MCQ", "Complete Dataset"],
        )
        dataset_count = st.number_input(
            "Number of sets",
            min_value=1,
            max_value=10,
            value=1,
        )

    with right:
        _render_html('<div class="panel-title">Source material</div>')
        _render_html('<p class="panel-hint">Provide a topic or extract one from a file.</p>')

        topic = ""

        if input_type == "Text":
            user_text = st.text_area(
                "Topic or source text",
                placeholder="e.g. Photosynthesis in plants, or paste a short passage…",
                height=320,
            )
            if user_text:
                topic = clean_text(user_text)

        elif input_type == "PDF":
            uploaded_pdf = st.file_uploader("Upload PDF", type=["pdf"])
            if uploaded_pdf:
                extracted_text = extract_text_from_pdf(uploaded_pdf)
                if extracted_text and extracted_text.startswith("OCR Extraction Failed:"):
                    st.error(
                        f"**OCR extraction failed**\n\n`{extracted_text}`\n\n"
                        f"For scanned PDFs, confirm Tesseract OCR is installed."
                    )
                    topic = None
                else:
                    if extracted_text and extracted_text.strip():
                        default_topic = extracted_text[:200].strip()
                        with st.expander("Extracted text preview", expanded=False):
                            st.write(extracted_text[:1000])
                    else:
                        st.warning("No text could be extracted from the PDF.")
                        default_topic = uploaded_pdf.name.split(".")[0] or "uploaded pdf"

                    topic = st.text_input(
                        "Confirm topic for generation",
                        value=default_topic,
                    )

        elif input_type == "Image":
            uploaded_image = st.file_uploader(
                "Upload image",
                type=["jpg", "jpeg", "png", "bmp", "gif"],
            )
            if uploaded_image:
                st.image(uploaded_image, width="stretch")
                with st.spinner("Reading text from image…"):
                    extracted_text = extract_text_from_image(uploaded_image)
                if extracted_text and extracted_text.startswith("Image OCR failed:"):
                    st.error(
                        f"**Image OCR failed**\n\n`{extracted_text}`\n\n"
                        f"Confirm Tesseract OCR is installed."
                    )
                    topic = None
                else:
                    if extracted_text and extracted_text.strip():
                        default_topic = extracted_text[:200].strip()
                        with st.expander("Extracted text preview", expanded=False):
                            st.write(extracted_text[:1000])
                    else:
                        st.warning(
                            "No text found in the image. Using the filename as a fallback topic."
                        )
                        default_topic = uploaded_image.name.split(".")[0] or "uploaded image"

                    topic = st.text_input(
                        "Confirm topic for generation",
                        value=default_topic,
                    )

    _render_html('<hr class="rule" />')

    _img_code, _img_msg = image_gen_status()
    if _img_code == "ready":
        generate_images = st.checkbox("Also generate related images (Stable Diffusion)", value=False)
        st.caption(_img_msg)
    else:
        generate_images = False
        st.caption(f"Image generation is off — {_img_msg}")

    _llm_code, _llm_msg = llm_status()
    if _llm_code == "ready":
        st.success(_llm_msg)
    else:
        st.warning(
            f"**Local AI is not ready** — {_llm_msg}\n\n"
            "Until then Generate uses a basic template (not real AI). "
            "Model path: `models/tinyllama/tinyllama.gguf` · Runtime: `bin/llama.cpp/llama-completion.exe`. "
            "Restart the app after fixing."
        )

    if st.button("Generate dataset", use_container_width=True):
        if topic:
            with st.spinner(
                "Generating with TinyLlama…"
                if _llm_code == "ready"
                else "Generating template fallback (AI not ready)…"
            ):
                outputs = [generate_ai_content(topic, dataset_type) for _ in range(dataset_count)]
                images = []
                if generate_images:
                    for i in range(dataset_count):
                        images.append(generate_dummy_image(topic, i + 1))

            st.session_state["outputs"] = outputs
            st.session_state["images"] = images
            st.session_state["topic"] = topic
            st.session_state["dataset_type"] = dataset_type
            st.session_state["llm_mode"] = _llm_code
            st.session_state["page"] = "output"
            st.rerun()
        else:
            st.warning("Add a topic or upload a file before generating.")

    _render_html(
        '<p class="app-credit"><a href="https://github.com/pathakaanya12" '
        'target="_blank" rel="noopener noreferrer">Made By Aanya Pathak</a></p>'
    )


# ---------------------------------------------------------------------------
# Output page
# ---------------------------------------------------------------------------

elif st.session_state["page"] == "output":
    inject_styles("app")

    _render_html(
        """
        <div class="app-bar">
          <div class="brand">
            """
        + ANEXA_PIXEL_MARK
        + """
          </div>
          <div class="place">Generated sets</div>
        </div>
        """
    )

    dataset_type = st.session_state.get("dataset_type", "")
    topic = st.session_state.get("topic", "")

    _render_html(
        f"""
        <div class="meta-strip">
          <div><div class="meta-k">Topic</div><div class="meta-v">{html.escape(topic or "-")}</div></div>
          <div><div class="meta-k">Format</div><div class="meta-v">{html.escape(dataset_type or "-")}</div></div>
          <div><div class="meta-k">Sets</div><div class="meta-v">{len(st.session_state["outputs"])}</div></div>
        </div>
        """
    )

    for index, output in enumerate(st.session_state["outputs"]):
        _render_html(
            f"""
            <div class="set-head">
              <h2>Set {index + 1}</h2>
              <span class="set-tag">{html.escape(dataset_type)}</span>
            </div>
            """
        )

        has_images = bool(st.session_state["images"])
        col1, col2 = st.columns([2, 1]) if has_images else (st.columns(1)[0], None)

        with col1:
            if dataset_type == "Summary":
                render_summary(output)
            elif dataset_type == "Q&A":
                render_qa(output)
            elif dataset_type == "MCQ":
                render_mcq(output)
            elif dataset_type == "Complete Dataset":
                summary_part, qa_part, mcq_part = parse_complete_dataset(output)
                tab_summary, tab_qa, tab_mcq = st.tabs(
                    ["Summary", "Q&A pairs", "MCQ options"]
                )
                with tab_summary:
                    render_summary(summary_part)
                with tab_qa:
                    render_qa(qa_part)
                with tab_mcq:
                    render_mcq(mcq_part)

        if has_images and col2:
            with col2:
                st.caption("Generated image")
                try:
                    st.image(st.session_state["images"][index], width="stretch")
                except Exception:
                    st.write("Image not available")

        st.markdown('<p class="export-label">Download</p>', unsafe_allow_html=True)
        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button(
                label="Download TXT",
                data=output,
                file_name=f"dataset_{index + 1}.txt",
                mime="text/plain",
                key=f"dl_txt_{index}",
                use_container_width=True,
            )
        with dl_col2:
            json_data = json.dumps(
                {
                    "topic": topic,
                    "dataset_type": dataset_type,
                    "set_number": index + 1,
                    "content": output,
                },
                indent=2,
            )
            st.download_button(
                label="Download JSON",
                data=json_data,
                file_name=f"dataset_{index + 1}.json",
                mime="application/json",
                key=f"dl_json_{index}",
                use_container_width=True,
            )

        st.markdown('<p class="export-label">Spreadsheet export</p>', unsafe_allow_html=True)

        if dataset_type == "Q&A":
            st.download_button(
                label="Q&A as CSV",
                data=convert_qa_to_csv(topic, output),
                file_name=f"dataset_{index + 1}_qa.csv",
                mime="text/csv",
                key=f"dl_csv_qa_{index}",
            )
        elif dataset_type == "MCQ":
            st.download_button(
                label="MCQ as CSV",
                data=convert_mcq_to_csv(topic, output),
                file_name=f"dataset_{index + 1}_mcq.csv",
                mime="text/csv",
                key=f"dl_csv_mcq_{index}",
            )
        elif dataset_type == "Complete Dataset":
            _, qa_content, mcq_content = parse_complete_dataset(output)
            csv_qa_col, csv_mcq_col = st.columns(2)
            with csv_qa_col:
                if qa_content:
                    st.download_button(
                        label="Q&A → CSV",
                        data=convert_qa_to_csv(topic, qa_content),
                        file_name=f"dataset_{index + 1}_qa.csv",
                        mime="text/csv",
                        key=f"dl_csv_qa_{index}",
                        use_container_width=True,
                    )
                else:
                    st.caption("Q&A CSV not available")
            with csv_mcq_col:
                if mcq_content:
                    st.download_button(
                        label="MCQ → CSV",
                        data=convert_mcq_to_csv(topic, mcq_content),
                        file_name=f"dataset_{index + 1}_mcq.csv",
                        mime="text/csv",
                        key=f"dl_csv_mcq_{index}",
                        use_container_width=True,
                    )
                else:
                    st.caption("MCQ CSV not available")

        _render_html('<hr class="rule" />')

    nav1, nav2 = st.columns(2)
    with nav1:
        if st.button("Back to workshop", use_container_width=True):
            st.session_state["page"] = "home"
            st.rerun()
    with nav2:
        if st.button("Back to home", type="secondary", use_container_width=True):
            st.session_state["page"] = "landing"
            st.rerun()

    _render_html(
        '<p class="app-credit"><a href="https://github.com/pathakaanya12" '
        'target="_blank" rel="noopener noreferrer">Made By Aanya Pathak</a></p>'
    )
