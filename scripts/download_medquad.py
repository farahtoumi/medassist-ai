"""
Télécharge MedQuAD (16 407 réponses des NIH, licence CC BY 4.0) et l'ajoute à la base de connaissances du RAG.

Usage :
    python scripts/download_medquad.py                     # télécharge l'archive depuis GitHub
    python scripts/download_medquad.py --source MedQuAD/   # ou utilise un clone local (git clone ...)
Puis réindexer : python scripts/ingest_knowledge.py (API arrêtée) ou POST /rag/ingest.

Sortie : data/medquad/medquad.jsonl (une ligne par paire question-réponse, avec l'URL de la page NIH d'origine).
Source : https://github.com/abachaa/MedQuAD — à citer : Ben Abacha & Demner-Fushman, BMC Bioinformatics 2019.
"""
import argparse
import io
import json
import sys
import tempfile
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.rag.medquad import CITATION, MEDQUAD_PATH, parse_medquad  # noqa: E402

COMMIT = "577bd37b96c02d1833b2c9eed2de9f96964e96cb"     # version figée, pour la reproductibilité
ARCHIVE = f"https://github.com/abachaa/MedQuAD/archive/{COMMIT}.zip"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, help="dossier MedQuAD déjà cloné (sinon téléchargement)")
    args = p.parse_args()

    if args.source:
        records = list(parse_medquad(args.source))
    else:
        print(f"Téléchargement de {ARCHIVE} (~ 20 Mo)...")
        with urllib.request.urlopen(ARCHIVE, timeout=300) as r:
            data = r.read()
        with tempfile.TemporaryDirectory() as tmp:
            zipfile.ZipFile(io.BytesIO(data)).extractall(tmp)
            records = list(parse_medquad(next(Path(tmp).iterdir())))

    MEDQUAD_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MEDQUAD_PATH, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (MEDQUAD_PATH.parent / "ATTRIBUTION.txt").write_text(
        f"{CITATION}\nhttps://github.com/abachaa/MedQuAD (commit {COMMIT})\n"
        "https://creativecommons.org/licenses/by/4.0/\n", encoding="utf-8")
    print(f"{len(records)} paires question-réponse -> {MEDQUAD_PATH}")
    for src, n in Counter(r["source"] for r in records).most_common():
        print(f"  {src:20s} {n}")


if __name__ == "__main__":
    main()
