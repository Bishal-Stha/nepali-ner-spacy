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
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --surface: #0f172a;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-hover: #0ea5e9;
      --per-bg: rgba(59, 130, 246, 0.18);
      --per-fg: #93c5fd;
      --per-bd: rgba(59, 130, 246, 0.45);
      --loc-bg: rgba(16, 185, 129, 0.18);
      --loc-fg: #6ee7b7;
      --loc-bd: rgba(16, 185, 129, 0.45);
      --org-bg: rgba(245, 158, 11, 0.18);
      --org-fg: #fcd34d;
      --org-bd: rgba(245, 158, 11, 0.45);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Noto Sans Devanagari", "Kohinoor Devanagari", system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.6;
      padding: 24px 16px;
    }
    .container {
      max-width: 800px;
      margin: 0 auto;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 12px;
      margin-bottom: 24px;
    }
    .title-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
    }
    h1 {
      margin: 0;
      font-size: 1.65rem;
      font-weight: 700;
      letter-spacing: -0.01em;
    }
    .model-badge {
      display: inline-flex;
      align-items: center;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 600;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      color: var(--accent);
      background: rgba(56, 189, 248, 0.12);
      border: 1px solid rgba(56, 189, 248, 0.35);
    }
    .subtitle {
      margin: 6px 0 0;
      color: var(--muted);
      font-size: 0.95rem;
    }
    .nav-links {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }
    .nav-links a {
      color: var(--accent);
      text-decoration: none;
      font-size: 0.875rem;
      padding: 6px 12px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--card);
      transition: border-color 0.15s ease;
    }
    .nav-links a:hover {
      border-color: var(--accent);
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      margin-bottom: 20px;
    }
    .card-top {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin-bottom: 10px;
    }
    label {
      font-weight: 600;
      font-size: 0.95rem;
    }
    .legend {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      font-size: 0.8rem;
    }
    .badge {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 3px 10px;
      border-radius: 999px;
      font-weight: 600;
      border: 1px solid transparent;
    }
    .b-PER, .ent-PER { background: var(--per-bg); color: var(--per-fg); border-color: var(--per-bd); }
    .b-LOC, .ent-LOC { background: var(--loc-bg); color: var(--loc-fg); border-color: var(--loc-bd); }
    .b-ORG, .ent-ORG { background: var(--org-bg); color: var(--org-fg); border-color: var(--org-bd); }
    textarea {
      width: 100%;
      min-height: 112px;
      padding: 12px 14px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      font-size: 1.05rem;
      line-height: 1.75;
      font-family: inherit;
      resize: vertical;
    }
    textarea:focus {
      outline: 2px solid var(--accent);
      border-color: transparent;
    }
    .samples {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin: 12px 0 16px;
    }
    .sample-btn {
      background: var(--surface);
      color: var(--muted);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 6px 12px;
      font-size: 0.84rem;
      font-family: inherit;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .sample-btn:hover {
      color: var(--text);
      border-color: var(--accent);
    }
    .actions {
      display: flex;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
    }
    .primary-btn {
      background: var(--accent);
      color: #0f172a;
      border: none;
      border-radius: 8px;
      padding: 10px 20px;
      font-size: 0.95rem;
      font-weight: 700;
      font-family: inherit;
      cursor: pointer;
      transition: background 0.15s ease;
    }
    .primary-btn:hover {
      background: var(--accent-hover);
    }
    .primary-btn:disabled {
      opacity: 0.6;
      cursor: not-allowed;
    }
    .status-text {
      color: var(--muted);
      font-size: 0.9rem;
    }
    .hidden { display: none; }
    .warning-box {
      margin-bottom: 14px;
      padding: 10px 12px;
      border-radius: 8px;
      background: rgba(234, 179, 8, 0.12);
      border: 1px solid rgba(234, 179, 8, 0.4);
      color: #fde047;
      font-size: 0.88rem;
    }
    .error-box {
      margin-top: 14px;
      padding: 10px 12px;
      border-radius: 8px;
      background: rgba(239, 68, 68, 0.12);
      border: 1px solid rgba(239, 68, 68, 0.4);
      color: #fca5a5;
      font-size: 0.88rem;
    }
    .output-label {
      font-size: 0.82rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      margin-bottom: 10px;
    }
    #output {
      font-size: 1.15rem;
      line-height: 2;
      min-height: 2.5rem;
      padding: 14px 16px;
      border-radius: 8px;
      background: var(--surface);
      border: 1px solid var(--border);
      white-space: pre-wrap;
      word-break: break-word;
    }
    mark.ent {
      display: inline;
      padding: 0.12em 0.42em;
      margin: 0 0.08em;
      border-radius: 6px;
      border: 1px solid transparent;
      font-weight: 500;
    }
    mark.ent-PER { background: var(--per-bg); color: var(--per-fg); border-color: var(--per-bd); }
    mark.ent-LOC { background: var(--loc-bg); color: var(--loc-fg); border-color: var(--loc-bd); }
    mark.ent-ORG { background: var(--org-bg); color: var(--org-fg); border-color: var(--org-bd); }
    .ent-tag {
      font-size: 0.68rem;
      font-weight: 700;
      margin-left: 0.35rem;
      opacity: 0.88;
      letter-spacing: 0.04em;
      vertical-align: middle;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }
    .table-wrap {
      margin-top: 16px;
      overflow-x: auto;
      border: 1px solid var(--border);
      border-radius: 8px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.92rem;
    }
    thead {
      background: var(--surface);
    }
    th, td {
      text-align: left;
      padding: 10px 14px;
      border-bottom: 1px solid var(--border);
    }
    th {
      color: var(--muted);
      font-size: 0.8rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    tbody tr:last-child td {
      border-bottom: none;
    }
    .span-cell {
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      color: var(--muted);
      font-size: 0.85rem;
    }
    @media (max-width: 600px) {
      body { padding: 16px 12px; }
      .card { padding: 16px; }
      h1 { font-size: 1.4rem; }
      #output { font-size: 1.05rem; padding: 12px; }
      th, td { padding: 8px 10px; }
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <div class="title-row">
          <h1>Nepali NER Highlighter</h1>
          <span class="model-badge">nepali-bio-logreg-viterbi</span>
        </div>
        <p class="subtitle">Extract <strong>PER</strong>, <strong>LOC</strong>, and <strong>ORG</strong> entities from Devanagari Nepali text.</p>
      </div>
      <nav class="nav-links">
        <a href="/docs">API Docs (/docs)</a>
        <a href="/health">Health (/health)</a>
      </nav>
    </header>

    <section class="card">
      <div class="card-top">
        <label for="input">Enter Devanagari Nepali text</label>
        <div class="legend" aria-label="Entity legend">
          <span class="badge b-PER">PER · Person</span>
          <span class="badge b-LOC">LOC · Location</span>
          <span class="badge b-ORG">ORG · Organization</span>
        </div>
      </div>

      <textarea id="input" placeholder="यहाँ देवनागरी नेपाली वाक्य लेख्नुहोस्...">डा. प्रवीण अधिकारी ले विराटनगर स्थित कोशी अस्पताल बाट काठमाडौं महानगरपालिका को स्वास्थ्य अभियान बारे जानकारी दिए ।</textarea>

      <div class="samples" aria-label="Sample Nepali sentences">
        <button type="button" class="sample-btn" data-sample="डा. प्रवीण अधिकारी ले विराटनगर स्थित कोशी अस्पताल बाट काठमाडौं महानगरपालिका को स्वास्थ्य अभियान बारे जानकारी दिए ।">स्वास्थ्य अभियान (Health)</button>
        <button type="button" class="sample-btn" data-sample="कप्तान रोहित पौडेल ले पोखरा रंगशाला मा नेपाल क्रिकेट संघ को खेल जिते ।">खेलकुद (Sports)</button>
        <button type="button" class="sample-btn" data-sample="काठमाडौंमा नेपाल राष्ट्र बैंकको बैठक सम्पन्न भयो।">विभक्ति सहित (Postpositions)</button>
        <button type="button" class="sample-btn" data-sample="Kathmandu ma program bhayo">Roman Nepali check</button>
      </div>

      <div class="actions">
        <button type="button" class="primary-btn" id="run">Highlight Entities</button>
        <span id="status-text" class="status-text"></span>
      </div>
      <div id="error-box" class="error-box hidden"></div>
    </section>

    <section class="card" aria-live="polite">
      <div id="warn" class="warning-box hidden"></div>
      <div class="output-label">Highlighted Entities</div>
      <div id="output"></div>
      <div id="table-wrap" class="table-wrap hidden">
        <table id="tbl">
          <thead>
            <tr>
              <th>Text</th>
              <th>Label</th>
              <th>Span</th>
            </tr>
          </thead>
          <tbody id="tbody"></tbody>
        </table>
      </div>
    </section>
  </div>

  <script>
    const input = document.getElementById('input');
    const runBtn = document.getElementById('run');
    const statusText = document.getElementById('status-text');
    const errorBox = document.getElementById('error-box');
    const output = document.getElementById('output');
    const warn = document.getElementById('warn');
    const tableWrap = document.getElementById('table-wrap');
    const tbody = document.getElementById('tbody');

    async function run() {
      errorBox.classList.add('hidden');
      runBtn.disabled = true;
      statusText.textContent = 'Extracting...';

      try {
        const res = await fetch('/extract', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: input.value })
        });
        if (!res.ok) {
          throw new Error(`Request failed with status ${res.status}`);
        }
        const data = await res.json();
        output.innerHTML = data.html || '<span style="color:#94a3b8;">No output.</span>';

        if (data.warning) {
          warn.textContent = data.warning;
          warn.classList.remove('hidden');
        } else {
          warn.classList.add('hidden');
        }

        tbody.innerHTML = '';
        if (data.entities && data.entities.length) {
          tableWrap.classList.remove('hidden');
          for (const e of data.entities) {
            const tr = document.createElement('tr');
            const td1 = document.createElement('td');
            td1.textContent = e.text;

            const td2 = document.createElement('td');
            const badge = document.createElement('span');
            badge.className = `badge b-${e.label}`;
            badge.textContent = e.label;
            td2.appendChild(badge);

            const td3 = document.createElement('td');
            td3.className = 'span-cell';
            td3.textContent = `${e.start}–${e.end}`;

            tr.append(td1, td2, td3);
            tbody.appendChild(tr);
          }
        } else {
          tableWrap.classList.add('hidden');
        }
        statusText.textContent = '';
      } catch (err) {
        statusText.textContent = '';
        errorBox.textContent = err instanceof Error ? err.message : 'Extraction failed.';
        errorBox.classList.remove('hidden');
      } finally {
        runBtn.disabled = false;
      }
    }

    runBtn.addEventListener('click', run);
    document.querySelectorAll('[data-sample]').forEach(btn => {
      btn.addEventListener('click', () => {
        input.value = btn.dataset.sample || '';
        run();
      });
    });
    run();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def demo_page() -> HTMLResponse:
    return HTMLResponse(content=DEMO_HTML)
