"""Indexe les fiches de data/knowledge/ dans Qdrant (Module 1).

Usage :  python scripts/ingest_knowledge.py
Avec Qdrant embarqué (QDRANT_URL vide), arrêtez l'API avant : un seul processus peut ouvrir le dossier.
Sinon, l'API expose aussi POST /rag/ingest.
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.rag import vectorstore  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")

if __name__ == "__main__":
    info = vectorstore.ingest()
    print(f"{info['documents']} documents, {info['chunks']} morceaux (dont {info['medquad_chunks']} MedQuAD) "
          f"indexés dans « {info['collection']} »")
    for q in ["Quels sont les symptômes du paludisme ?", "How is type 2 diabetes treated?", "ما هي أعراض السكري؟"]:
        best = vectorstore.search(q, k=1)
        print(f"  test : {q!r} -> {best[0]['source']} / {best[0]['title'][:60]}" if best else f"  test : {q!r} -> rien")
