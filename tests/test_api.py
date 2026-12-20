"""API tests for the FastAPI Nepali NER highlighter service."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["entities_supported"] == ["PER", "LOC", "ORG"]
    assert data["sentences_trained"] > 0


def test_demo_page_serves_html() -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Nepali NER Highlighter" in resp.text


def test_extract_returns_valid_spans_and_highlight_html() -> None:
    text = "डा. रमा अधिकारी ले त्रिभुवन विश्वविद्यालय बाट काठमाडौं मा बोलिन् ।"
    resp = client.post("/extract", json={"text": text})
    assert resp.status_code == 200
    data = resp.json()
    assert data["text"] == text
    assert data["warning"] is None
    assert len(data["entities"]) >= 1
    assert "<mark" in data["html"]

    for ent in data["entities"]:
        assert 0 <= ent["start"] < ent["end"] <= len(text)
        assert text[ent["start"] : ent["end"]] == ent["text"]
        assert ent["label"] in {"PER", "LOC", "ORG"}


def test_extract_handles_empty_and_roman_nepali() -> None:
    empty_resp = client.post("/extract", json={"text": "   "})
    assert empty_resp.status_code == 200
    empty_data = empty_resp.json()
    assert empty_data["entities"] == []
    assert empty_data["html"] == ""
    assert empty_data["warning"] is not None

    roman_resp = client.post("/extract", json={"text": "Kathmandu ma program bhayo"})
    assert roman_resp.status_code == 200
    roman_data = roman_resp.json()
    assert roman_data["warning"] is not None
    assert "Devanagari" in roman_data["warning"]


def test_extract_escapes_html_in_input() -> None:
    payload = "<script>alert(1)</script> काठमाडौं"
    resp = client.post("/extract", json={"text": payload})
    assert resp.status_code == 200
    out_html = resp.json()["html"]
    assert "<script>" not in out_html
    assert "&lt;script&gt;" in out_html
