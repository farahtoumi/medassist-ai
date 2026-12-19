"""Tests de l'API REST de bout en bout (FastAPI TestClient)."""
import json

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["indexed_chunks"] > 0


def test_catalog_languages(client):
    fr = client.get("/catalog", params={"lang": "fr"}).json()
    ar = client.get("/catalog", params={"lang": "ar"}).json()
    assert any(s["label"] == "Toux" for s in fr["symptoms"])
    assert any(s["label"] == "سعال" for s in ar["symptoms"])


def test_chat(client):
    r = client.post("/chat", json={"question": "What are the symptoms of malaria?"}).json()
    assert r["lang"] == "en" and r["sources"] and r["disclaimer"]


def test_chat_validation(client):
    assert client.post("/chat", json={"question": ""}).status_code == 422


def test_predict_from_free_text(client):
    r = client.post("/symptoms/predict", json={"text": "fièvre élevée, frissons, sueurs et maux de tête", "lang": "fr"})
    body = r.json()
    assert r.status_code == 200 and body["predictions"][0]["disease"] == "malaria"


def test_predict_without_symptoms(client):
    assert client.post("/symptoms/predict", json={"symptoms": [], "lang": "fr"}).status_code == 422


def test_annotation_endpoints(client):
    pre = client.post("/annotation/preannotate", json={"texts": ["Toux et fièvre, paracétamol."]}).json()
    assert pre["stats"]["n_entities"] == 3
    bio = client.post("/annotation/bio", json=pre["records"]).json()
    assert "B-DRUG" in bio["conll"]
    content = "\n".join(json.dumps(r, ensure_ascii=False) for r in pre["records"]).encode()
    imp = client.post("/annotation/import", files={"file": ("export.jsonl", content)}).json()
    assert imp["records"][0]["label"] == pre["records"][0]["label"]


def test_analytics_and_pdf(client):
    assert client.get("/analytics/dataset").json()["n_patients"] > 0
    assert client.get("/analytics/model").json()["best_model"]
    assert client.get("/analytics/usage").json()["n_events"] >= 1
    for lang in ("fr", "ar"):
        pdf = client.get("/reports/dashboard.pdf", params={"lang": lang})
        assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"
    pdf = client.post("/reports/prediction.pdf", json={"symptoms": ["cough", "high_fever"], "lang": "en"})
    assert pdf.content[:4] == b"%PDF"


def test_api_key(client, monkeypatch):
    object.__setattr__(settings, "api_key", "secret")
    try:
        assert client.get("/catalog").status_code == 401
        assert client.get("/catalog", headers={"X-API-Key": "secret"}).status_code == 200
        assert client.get("/health").status_code == 200          # la santé reste publique
    finally:
        object.__setattr__(settings, "api_key", "")
