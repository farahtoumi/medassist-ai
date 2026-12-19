"""
API REST de MedAssist-AI (FastAPI).

Lancement :  uvicorn app.main:app --reload --port 8000
Documentation interactive (Swagger) : http://localhost:8000/docs
"""
import logging
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from typing import Literal

import json
import os

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

from . import __version__
from .analytics import stats
from .annotation import core as ann
from .catalog import check_red_flags, extract_symptoms, load_catalog
from .config import ROOT, settings
from .db import log_event
from .i18n import DISCLAIMER, detect_language
from .rag import chain, vectorstore
from .rag.embeddings import describe as describe_retrieval
from .rag.llm import describe as describe_llm
from .reports.pdf import dashboard_report, prediction_report
from .symptoms.model import load_metrics, load_predictor, train

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s : %(message)s")
log = logging.getLogger("medassist")
Lang = Literal["fr", "en", "ar"]


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Au démarrage : données de démo, modèle et index créés automatiquement s'ils manquent."""
    if not settings.catalog_path.exists():
        log.info("Pas de données : génération des données de démonstration")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_demo_data.py")], check=True)
    load_predictor()
    from .rag.medquad import MEDQUAD_PATH
    if settings.include_medquad and not MEDQUAD_PATH.exists() and os.getenv("MEDQUAD_AUTO_DOWNLOAD") == "1":
        log.info("Téléchargement de MedQuAD (MEDQUAD_AUTO_DOWNLOAD=1)")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "download_medquad.py")], check=True)
    if vectorstore.count() == 0:
        log.info("Index Qdrant vide : indexation des fiches médicales")
        vectorstore.ingest()
    yield


app = FastAPI(title="MedAssist-AI API", version=__version__, lifespan=lifespan,
              description="Assistant médical intelligent multilingue (FR/EN/AR) : chatbot RAG, analyse de "
                          "symptômes explicable, annotation médicale et statistiques. "
                          "Outil d'information : ne remplace pas un avis médical.")
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
                   allow_methods=["*"], allow_headers=["*"])


def check_api_key(x_api_key: str | None = Header(default=None)):
    """Si API_KEY est défini dans .env, chaque requête doit envoyer l'en-tête X-API-Key."""
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Clé API invalide ou absente (en-tête X-API-Key)")


secured = [Depends(check_api_key)]


# ------------------------------------------------------------------ schémas
class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    lang: Lang | None = None
    k: int = Field(default=4, ge=1, le=10)
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)


class ExtractRequest(BaseModel):
    text: str = Field(min_length=1, max_length=3000)


class PredictRequest(BaseModel):
    symptoms: list[str] = Field(default_factory=list, max_length=60)
    text: str | None = Field(default=None, max_length=3000, description="Texte libre, analysé en plus de la liste")
    lang: Lang = "fr"
    top_k: int = Field(default=3, ge=1, le=10)


class AnnotateRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=500)
    lang: Lang | None = None


class Record(BaseModel):
    id: int | str | None = None
    text: str
    lang: str = ""
    label: list[list] = Field(default_factory=list)


class AgreementRequest(BaseModel):
    annotator_a: list[Record]
    annotator_b: list[Record]


# ------------------------------------------------------------------ général
@app.get("/health", tags=["Général"])
def health():
    return {"status": "ok", "version": __version__, "llm": describe_llm(),
            "retrieval": describe_retrieval(),  "indexed_chunks": vectorstore.count(),
            "dataset": load_catalog().get("source")}


@app.get("/catalog", tags=["Général"], dependencies=secured)
def catalog(lang: Lang = "fr"):
    cat = load_catalog()
    return {
        "source": cat.get("source"),
        "symptoms": sorted(({"key": k, "label": v.get(lang) or v["en"]} for k, v in cat["symptoms"].items()),
                           key=lambda s: s["label"]),
        "diseases": [{"key": k, "label": d["name"].get(lang, d["name"]["en"]), "icd10": d.get("icd10", "")}
                     for k, d in cat["diseases"].items()],
        "disclaimer": DISCLAIMER[lang],
    }


# ------------------------------------------------------------------ Module 1 : RAG
@app.post("/chat", tags=["Module 1 — Chatbot RAG"], dependencies=secured)
def chat(req: ChatRequest):
    t0 = time.perf_counter()
    res = chain.answer(req.question, req.lang, req.k, [h.model_dump() for h in req.history])
    log_event("chat", res["lang"], res["mode"], emergency=res["emergency"], latency_ms=1000 * (time.perf_counter() - t0))
    return res


@app.get("/rag/search", tags=["Module 1 — Chatbot RAG"], dependencies=secured)
def rag_search(q: str = Query(min_length=2, max_length=500), k: int = Query(4, ge=1, le=20), lang: Lang | None = None):
    return {"query": q, "results": vectorstore.search(q, k=k, lang=lang)}


@app.post("/rag/ingest", tags=["Module 1 — Chatbot RAG"], dependencies=secured)
def rag_ingest():
    return vectorstore.ingest()


# ------------------------------------------------------------------ Module 2 : symptômes
@app.post("/symptoms/extract", tags=["Module 2 — Analyse de symptômes"], dependencies=secured)
def symptoms_extract(req: ExtractRequest):
    lang = detect_language(req.text)
    found = extract_symptoms(req.text)
    cat = load_catalog()["symptoms"]
    return {"lang": lang, "symptoms": [{"key": s, "label": cat[s].get(lang) or cat[s]["en"]} for s in found]}


@app.post("/symptoms/predict", tags=["Module 2 — Analyse de symptômes"], dependencies=secured)
def symptoms_predict(req: PredictRequest):
    t0 = time.perf_counter()
    symptoms = list(req.symptoms)
    if req.text:
        symptoms += extract_symptoms(req.text)
    if not symptoms:
        raise HTTPException(422, "Aucun symptôme reconnu : choisissez-les dans la liste ou décrivez-les autrement.")
    res = load_predictor().predict(symptoms, req.lang, req.top_k)
    if req.text:
        res["alerts"] = list(dict.fromkeys(res["alerts"] + check_red_flags(text=req.text, lang=req.lang)))
    top = res["predictions"][0] if res["predictions"] else {}
    log_event("symptoms", req.lang, top.get("disease", ""), top.get("urgency", ""), bool(res["alerts"]),
              1000 * (time.perf_counter() - t0))
    return res


@app.get("/symptoms/metrics", tags=["Module 2 — Analyse de symptômes"], dependencies=secured)
def symptoms_metrics():
    return load_metrics()


@app.post("/symptoms/train", tags=["Module 2 — Analyse de symptômes"], dependencies=secured)
def symptoms_train():
    m = train()
    return {"best_model": m["best_model"], "test": m["test"], "comparison": m["model_comparison_cv"]}


# ------------------------------------------------------------------ Module 3 : annotation
@app.post("/annotation/preannotate", tags=["Module 3 — Annotation"], dependencies=secured)
def annotation_preannotate(req: AnnotateRequest):
    records = [{"id": i, "text": t, "lang": req.lang or detect_language(t), "label": ann.preannotate(t)}
               for i, t in enumerate(req.texts, start=1)]
    log_event("annotation", req.lang or "", f"{len(records)} textes")
    return {"records": records, "label_studio": ann.to_label_studio(records), "stats": ann.stats(records)}


@app.post("/annotation/import", tags=["Module 3 — Annotation"], dependencies=secured)
async def annotation_import(file: UploadFile = File(...)):
    """Lit un export Doccano (.jsonl) ou Label Studio (.json) et le convertit au format pivot."""
    raw = (await file.read()).decode("utf-8-sig")
    try:
        if (file.filename or "").endswith(".json"):
            records = ann.from_label_studio(json.loads(raw))
        else:
            records = [ann.normalize_doccano(json.loads(line)) for line in raw.splitlines() if line.strip()]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise HTTPException(422, f"Fichier illisible : {exc}") from exc
    return {"records": records, "stats": ann.stats(records)}


@app.post("/annotation/bio", tags=["Module 3 — Annotation"], dependencies=secured)
def annotation_bio(records: list[Record]):
    bio = [ann.to_bio(r.model_dump()) for r in records]
    return {"records": bio, "conll": ann.to_conll(bio)}


@app.post("/annotation/agreement", tags=["Module 3 — Annotation"], dependencies=secured)
def annotation_agreement(req: AgreementRequest):
    return ann.agreement([r.model_dump() for r in req.annotator_a], [r.model_dump() for r in req.annotator_b])


# ------------------------------------------------------------------ Module 4 : statistiques et rapports
@app.get("/analytics/dataset", tags=["Module 4 — Dashboard"], dependencies=secured)
def analytics_dataset(lang: Lang = "fr"):
    return stats.dataset_overview(lang)


@app.get("/analytics/model", tags=["Module 4 — Dashboard"], dependencies=secured)
def analytics_model(lang: Lang = "fr"):
    return stats.model_overview(lang)


@app.get("/analytics/usage", tags=["Module 4 — Dashboard"], dependencies=secured)
def analytics_usage(lang: Lang = "fr"):
    return stats.usage_overview(lang)


@app.post("/reports/prediction.pdf", tags=["Module 4 — Dashboard"], dependencies=secured)
def report_prediction(req: PredictRequest):
    res = symptoms_predict(req)
    pdf = prediction_report(res, req.lang)
    log_event("report", req.lang, "prediction")
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": 'attachment; filename="medassist_analyse.pdf"'})


@app.get("/reports/dashboard.pdf", tags=["Module 4 — Dashboard"], dependencies=secured)
def report_dashboard(lang: Lang = "fr"):
    pdf = dashboard_report(stats.dataset_overview(lang), stats.model_overview(lang), stats.usage_overview(lang), lang)
    log_event("report", lang, "dashboard")
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": 'attachment; filename="medassist_dashboard.pdf"'})
