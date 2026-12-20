"""FastAPI Nepali NER highlighting service and minimal inline HTML demo."""

from __future__ import annotations

import html
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.dataset import ENTITY_TYPES, is_devanagari, load_splits
from src.tagger import NepaliSequenceTagger

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = REPO_ROOT / "models" / "nepali_tagger.pkl"
BIO_PATH = REPO_ROOT / "data" / "nepali_ner_bio.txt"
SPLIT_PATH = REPO_ROOT / "data" / "split_indices.json"


class ExtractRequest(BaseModel):
    text: str = Field(default="", description="Nepali Devanagari text to analyze.")


class EntityOut(BaseModel):
    text: str
    label: str
    start: int
    end: int


class ExtractResponse(BaseModel):
    text: str
    entities: List[EntityOut]
    html: str
    warning: Optional[str] = None


def _load_or_train_tagger() -> tuple[NepaliSequenceTagger, int]:
    train, _, _ = load_splits(BIO_PATH, SPLIT_PATH)
    if MODEL_PATH.exists():
        return NepaliSequenceTagger.load(MODEL_PATH), len(train)
    tagger = NepaliSequenceTagger(c=3.0)
    tagger.fit(train)
    return tagger, len(train)


def render_highlight_html(text: str, entities: List[dict]) -> str:
    """Safely escape raw text and wrap non-overlapping entity spans in <mark> tags."""
    if not text:
        return ""
    parts: List[str] = []
    cursor = 0
    for ent in sorted(entities, key=lambda e: (e["start"], e["end"])):
        start, end, label = ent["start"], ent["end"], ent["label"]
        if start < cursor or not (0 <= start < end <= len(text)):
            continue
        if start > cursor:
            parts.append(html.escape(text[cursor:start]))
        safe_span = html.escape(text[start:end])
        safe_label = html.escape(label)
        parts.append(
            f'<mark class="ent ent-{safe_label}" data-label="{safe_label}">'
            f'{safe_span}<span class="ent-tag">{safe_label}</span></mark>'
        )
        cursor = end
    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))
    return "".join(parts)


app = FastAPI(
    title="Nepali NER Highlighter",
    description="Devanagari Nepali Named-Entity Recognition (PER / LOC / ORG) API.",
    version="1.0.0",
)

_TAGGER: Optional[NepaliSequenceTagger] = None
_TRAIN_SENTENCES = 0


def get_tagger() -> tuple[NepaliSequenceTagger, int]:
    global _TAGGER, _TRAIN_SENTENCES
    if _TAGGER is None:
        _TAGGER, _TRAIN_SENTENCES = _load_or_train_tagger()
    return _TAGGER, _TRAIN_SENTENCES


@app.get("/health")
def health() -> dict:
    _, n_train = get_tagger()
    return {
        "status": "ok",
        "model": "nepali-bio-logreg-viterbi",
        "entities_supported": list(ENTITY_TYPES),
        "sentences_trained": n_train,
    }


@app.post("/extract", response_model=ExtractResponse)
def extract_entities(payload: ExtractRequest) -> ExtractResponse:
    text = payload.text or ""
    if not text.strip():
        return ExtractResponse(
            text=text,
            entities=[],
            html="",
            warning="Empty input text.",
        )

    warning: Optional[str] = None
    if not is_devanagari(text):
        warning = (
            "Input appears non-Devanagari (e.g., Roman Nepali or English). "
            "This model is trained on Devanagari Nepali only; results may be unreliable."
        )

    tagger, _ = get_tagger()
    _, _, entities = tagger.predict_text(text)
    rendered = render_highlight_html(text, entities)

    return ExtractResponse(
        text=text,
        entities=[EntityOut(**e) for e in entities],
        html=rendered,
        warning=warning,
    )


DEMO_HTML = """<!doctype html>
<html lang="ne">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Nepali NER Highlighter</title>
  <style>
    :root { --bg: #f8fafc; --card: #ffffff; --text: #0f172a; --muted: #475569; --border: #e2e8f0; }
    body { font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); max-width: 780px; margin: 2rem auto; padding: 0 1rem; line-height: 1.6; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 1.25rem; box-shadow: 0 1px 3px rgba(0,0,0,0.04); margin-bottom: 1rem; }
    h1 { font-size: 1.5rem; margin: 0 0 0.25rem; }
    .sub { color: var(--muted); font-size: 0.95rem; margin-bottom: 1rem; }
    textarea { width: 100%; min-height: 100px; font-size: 1rem; padding: 0.75rem; border: 1px solid #cbd5e1; border-radius: 8px; box-sizing: border-box; font-family: inherit; }
    .actions { display: flex; gap: 0.5rem; flex-wrap: wrap; margin-top: 0.75rem; }
    button { padding: 0.5rem 0.95rem; border-radius: 8px; border: 1px solid #cbd5e1; background: #fff; cursor: pointer; font-size: 0.9rem; }
    button.primary { background: #0f172a; color: #fff; border-color: #0f172a; }
    .legend { display: flex; gap: 0.6rem; font-size: 0.85rem; margin-bottom: 0.75rem; }
    .badge, .ent { padding: 0.1rem 0.35rem; border-radius: 5px; font-weight: 500; }
    .ent-PER, .b-PER { background: #dbeafe; color: #1e3a8a; }
    .ent-LOC, .b-LOC { background: #dcfce7; color: #14532d; }
    .ent-ORG, .b-ORG { background: #fef3c7; color: #78350f; }
    .ent-tag { font-size: 0.68rem; font-weight: 700; margin-left: 0.25rem; opacity: 0.8; letter-spacing: 0.03em; }
    #output { font-size: 1.15rem; min-height: 2rem; white-space: pre-wrap; }
    #warn { color: #b45309; background: #fffbeb; border: 1px solid #fde68a; padding: 0.5rem 0.75rem; border-radius: 8px; margin-bottom: 0.75rem; display: none; font-size: 0.9rem; }
    table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
    th, td { text-align: left; padding: 0.4rem 0.5rem; border-bottom: 1px solid var(--border); }
  </style>
</head>
<body>
  <h1>Nepali NER Highlighter</h1>
  <p class="sub">Extract <strong>PER</strong>, <strong>LOC</strong>, and <strong>ORG</strong> entities from Devanagari Nepali text.</p>
  <div class="card">
    <div class="legend">
      <span class="badge b-PER">PER (Person)</span>
      <span class="badge b-LOC">LOC (Location)</span>
      <span class="badge b-ORG">ORG (Organization)</span>
    </div>
    <textarea id="input">डा. प्रवीण अधिकारी ले विराटनगर स्थित कोशी अस्पताल बाट काठमाडौं महानगरपालिका को स्वास्थ्य अभियान बारे जानकारी दिए ।</textarea>
    <div class="actions">
      <button class="primary" id="run">Highlight Entities</button>
      <button type="button" data-sample="कप्तान रोहित पौडेल ले पोखरा रंगशाला मा नेपाल क्रिकेट संघ को खेल जिते ।">Sports example</button>
      <button type="button" data-sample="काठमाडौंमा नेपाल राष्ट्र बैंकको बैठक सम्पन्न भयो।">Attached postpositions</button>
      <button type="button" data-sample="Kathmandu ma program bhayo">Roman Nepali test</button>
    </div>
  </div>
  <div class="card">
    <div id="warn"></div>
    <div id="output"></div>
    <table id="tbl" style="margin-top:0.75rem; display:none;">
      <thead><tr><th>Entity</th><th>Label</th><th>Offsets</th></tr></thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>
  <script>
    const input = document.getElementById('input');
    const output = document.getElementById('output');
    const warn = document.getElementById('warn');
    const tbl = document.getElementById('tbl');
    const tbody = document.getElementById('tbody');

    async function run() {
      const res = await fetch('/extract', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: input.value })
      });
      const data = await res.json();
      output.innerHTML = data.html || '<span style="color:#94a3b8;">No output.</span>';
      if (data.warning) { warn.textContent = data.warning; warn.style.display = 'block'; }
      else { warn.style.display = 'none'; }
      tbody.innerHTML = '';
      if (data.entities.length) {
        tbl.style.display = 'table';
        for (const e of data.entities) {
          const tr = document.createElement('tr');
          const td1 = document.createElement('td'); td1.textContent = e.text;
          const td2 = document.createElement('td'); td2.textContent = e.label;
          const td3 = document.createElement('td'); td3.textContent = `${e.start}–${e.end}`;
          tr.append(td1, td2, td3);
          tbody.appendChild(tr);
        }
      } else {
        tbl.style.display = 'none';
      }
    }

    document.getElementById('run').addEventListener('click', run);
    document.querySelectorAll('[data-sample]').forEach(btn => {
      btn.addEventListener('click', () => { input.value = btn.dataset.sample; run(); });
    });
    run();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def demo_page() -> HTMLResponse:
    return HTMLResponse(content=DEMO_HTML)
