"""
Lecture de MedQuAD (Ben Abacha & Demner-Fushman, BMC Bioinformatics 2019), licence CC BY 4.0.

MedQuAD contient 47 457 paires question-réponse issues de 12 sites des NIH. Les réponses de 3 sous-ensembles
MedlinePlus (A.D.A.M., Drugs, Herbs) ont été retirées par les auteurs pour des raisons de droits :
il reste 16 407 paires avec réponse, que l'on utilise comme base de connaissances.

Identifiant d'une réponse : <source>_<id du document>_Sec<numéro de la paire>, par ex. « GARD_0004375_Sec1 ».
C'est le format utilisé par les jugements de pertinence (qrels) de MedQuAD, ce qui permet l'évaluation.
"""
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from ..config import settings

MEDQUAD_PATH = settings.data_dir / "medquad" / "medquad.jsonl"
CITATION = ("Ben Abacha A., Demner-Fushman D. A Question-Entailment Approach to Question Answering. "
            "BMC Bioinformatics 20, 511 (2019). Données MedQuAD, licence CC BY 4.0.")
SOURCE_NAMES = {
    "CancerGov": "National Cancer Institute (cancer.gov)", "GARD": "NIH Genetic and Rare Diseases (GARD)",
    "GHR": "NIH Genetics Home Reference", "MPlusHealthTopics": "MedlinePlus Health Topics (NLM)",
    "NIDDK": "NIDDK (NIH)", "NINDS": "NINDS (NIH)", "NIHSeniorHealth": "NIH SeniorHealth",
    "NHLBI": "NHLBI (NIH)", "CDC": "Centers for Disease Control and Prevention (CDC)",
}


def clean(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text or "")
    text = re.sub(r"\s*\n\s*", "\n", text)
    return text.strip()


def parse_medquad(root: Path):
    """Parcourt les fichiers XML de MedQuAD et renvoie les paires qui ont une réponse."""
    for path in sorted(Path(root).glob("*_*/*.xml")):
        doc = ET.parse(path).getroot()
        source, doc_id, url = doc.get("source"), doc.get("id"), doc.get("url", "")
        focus = clean(doc.findtext("Focus") or "")
        for qa in doc.iter("QAPair"):
            answer = clean(qa.findtext("Answer") or "")
            if not answer:
                continue
            q = qa.find("Question")
            yield {
                "id": f"{source}_{doc_id}_Sec{qa.get('pid')}",
                "source": source, "url": url, "focus": focus,
                "qtype": q.get("qtype", "") if q is not None else "",
                "question": clean(q.text if q is not None else ""),
                "answer": answer,
            }


def load_medquad(path: Path = MEDQUAD_PATH) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def split_answer(answer: str, max_chars: int = 1200) -> list[str]:
    """Découpe une longue réponse en morceaux d'environ max_chars, aux limites de phrase."""
    if len(answer) <= max_chars:
        return [answer]
    sentences = re.split(r"(?<=[.!?])\s+|\n", answer)
    chunks, cur = [], ""
    for s in sentences:
        if cur and len(cur) + len(s) + 1 > max_chars:
            chunks.append(cur.strip())
            cur = ""
        cur += s + " "
    if cur.strip():
        chunks.append(cur.strip())
    return chunks
