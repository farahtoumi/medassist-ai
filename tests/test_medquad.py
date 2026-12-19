"""MedQuAD : lecture du format XML, découpage, et index en mémoire (utilisé quand la base dépasse
la limite du Qdrant embarqué)."""
import json

import pytest

from app.rag import chain, medquad, vectorstore

XML = """<?xml version="1.0" encoding="UTF-8"?>
<Document id="0000042" source="GARD" url="https://rarediseases.info.nih.gov/gard/42/example">
<Focus>Marfan syndrome</Focus>
<QAPairs>
  <QAPair pid="1"><Question qid="0000042-1" qtype="information">What is (are) Marfan syndrome ?</Question>
  <Answer>Marfan syndrome is a disorder that affects the connective tissue. It can affect the heart,
  blood vessels, eyes, bones and joints.</Answer></QAPair>
  <QAPair pid="2"><Question qid="0000042-2" qtype="treatment">What are the treatments for Marfan syndrome ?</Question>
  <Answer></Answer></QAPair>
</QAPairs></Document>"""


def test_parse_keeps_only_answered_pairs(tmp_path):
    folder = tmp_path / "2_GARD_QA"
    folder.mkdir()
    (folder / "0000042.xml").write_text(XML, encoding="utf-8")
    records = list(medquad.parse_medquad(tmp_path))
    assert len(records) == 1
    r = records[0]
    assert r["id"] == "GARD_0000042_Sec1"          # même format que les qrels de MedQuAD
    assert r["url"].startswith("https://rarediseases") and r["qtype"] == "information"


def test_split_answer():
    long = " ".join(["This is a sentence about a disease."] * 100)
    chunks = medquad.split_answer(long, max_chars=300)
    assert len(chunks) > 1 and all(len(c) <= 340 for c in chunks)


@pytest.fixture
def memory_index_with_medquad(monkeypatch, tmp_path):
    record = {"id": "GARD_0000042_Sec1", "source": "GARD", "url": "https://rarediseases.info.nih.gov/gard/42/example",
              "focus": "Marfan syndrome", "qtype": "information", "question": "What is (are) Marfan syndrome ?",
              "answer": "Marfan syndrome is a disorder that affects the connective tissue of the heart and eyes."}
    path = tmp_path / "medquad.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    monkeypatch.setattr(vectorstore, "load_medquad", lambda: medquad.load_medquad(path))
    object.__setattr__(vectorstore.settings, "include_medquad", True)     # Settings est figé (frozen)
    monkeypatch.setattr(vectorstore, "LOCAL_QDRANT_MAX", 10)       # force l'index en mémoire
    info = vectorstore.ingest()
    yield info
    object.__setattr__(vectorstore.settings, "include_medquad", False)
    monkeypatch.undo()
    vectorstore._memory = None
    vectorstore.ingest()                                            # remet l'index normal pour les autres tests


def test_memory_backend_and_source_citation(memory_index_with_medquad):
    assert memory_index_with_medquad["backend"] == "memory"
    assert memory_index_with_medquad["medquad_chunks"] == 1
    hits = chain.retrieve("What is Marfan syndrome?", "en")
    assert hits and hits[0]["doc_id"] == "GARD_0000042_Sec1"
    assert hits[0]["url"].startswith("https://rarediseases") and "MedQuAD" in hits[0]["origin"]
    # les fiches locales restent trouvables avec le même index
    assert chain.retrieve("Quels sont les symptômes du paludisme ?", "fr")
