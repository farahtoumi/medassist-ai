"""
Annotation médicale multilingue (Module 3).

Chaîne de travail proposée :
  1. pré-annotation automatique par dictionnaire (maladies, symptômes, médicaments) ;
  2. correction humaine dans Doccano ou Label Studio (import du fichier JSONL produit ici) ;
  3. export de l'outil -> conversion en BIO (format standard pour entraîner un modèle NER) ;
  4. contrôle qualité : accord inter-annotateurs (kappa de Cohen) et F1 entre deux annotations.

Format pivot utilisé partout (celui de Doccano) :
  {"id": 1, "text": "...", "lang": "fr", "label": [[début, fin, "SYMPTOM"], ...]}
Les positions sont des indices de caractères dans le texte original (fin exclue).
"""
import json
import re
import unicodedata
from collections import Counter
from functools import lru_cache

from sklearn.metrics import cohen_kappa_score

from ..catalog import load_catalog
from ..config import settings

LABELS = ["DISEASE", "SYMPTOM", "DRUG"]
ARABIC = re.compile(r"[\u0600-\u06FF]")
ARABIC_MAP = {"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي"}


# ---------------------------------------------------------------- normalisation avec suivi des positions
def _norm_char(ch: str) -> str:
    ch = ARABIC_MAP.get(ch, ch)
    if "\u064B" <= ch <= "\u0652" or ch == "\u0640":       # tashkeel et tatweel : supprimés
        return ""
    ch = ch.replace("’", "'")
    return "".join(c for c in unicodedata.normalize("NFKD", ch.lower()) if not unicodedata.combining(c))


def normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Texte normalisé + pour chaque caractère normalisé, sa position dans le texte original.
    On peut ainsi chercher « fievre » dans « Fièvre » et retrouver les bonnes positions."""
    out, mapping = [], []
    for i, ch in enumerate(text):
        for c in _norm_char(ch):
            out.append(c)
            mapping.append(i)
    return "".join(out), mapping


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", normalize_with_map(s)[0]).strip()


# ---------------------------------------------------------------- lexique
@lru_cache
def build_lexicon() -> list[tuple[str, str]]:
    """(forme normalisée, étiquette), triée de la plus longue à la plus courte."""
    cat = load_catalog()
    entries = set()
    for key, names in cat["symptoms"].items():
        for lang in ("fr", "en", "ar"):
            for form in {names.get(lang, ""), re.sub(r"\s*\(.*?\)", "", names.get(lang, ""))}:
                if len(form) >= 3:
                    entries.add((_norm(form), "SYMPTOM"))
    syn = settings.data_dir / "demo" / "symptom_synonyms.json"
    if syn.exists():
        for k, words in json.loads(syn.read_text(encoding="utf-8")).items():
            if not k.startswith("_"):
                entries.update((_norm(w), "SYMPTOM") for w in words if len(w) >= 3)
    for d in cat["diseases"].values():
        for name in d["name"].values():
            entries.add((_norm(re.sub(r"\s*\(.*?\)", "", name)), "DISEASE"))
            for inner in re.findall(r"\((.*?)\)", name):
                entries.add((_norm(inner), "DISEASE"))
    extra = settings.data_dir / "annotation" / "lexicon_extra.json"
    if extra.exists():
        for lab, words in json.loads(extra.read_text(encoding="utf-8")).items():
            if lab in LABELS:
                entries.update((_norm(w), lab) for w in words)
    # une forme ne garde qu'une étiquette ; priorité DISEASE > DRUG > SYMPTOM (ex. « migraine »)
    best = {}
    for form, lab in entries:
        if form and (form not in best or LABELS.index(lab) < LABELS.index(best[form])):
            best[form] = lab
    return sorted(best.items(), key=lambda t: -len(t[0]))


def preannotate(text: str) -> list[list]:
    """Recherche du plus long au plus court, sans chevauchement."""
    norm, mapping = normalize_with_map(text)
    taken = [False] * len(norm)
    spans = []
    for form, lab in build_lexicon():
        if ARABIC.search(form):
            # en arabe les préfixes (و، ب، ل، ف) se collent au mot : on accepte un préfixe d'une lettre
            pattern = rf"(?<![\w])(?:[وبلفك])?({re.escape(form)})(?![\w])"
        else:
            pattern = rf"(?<![\w])({re.escape(form)})(?![\w])"
        for m in re.finditer(pattern, norm):
            s, e = m.span(1)
            if any(taken[s:e]):
                continue
            for i in range(s, e):
                taken[i] = True
            spans.append([mapping[s], mapping[e - 1] + 1, lab])
    return sorted(spans)


def preannotate_records(records: list[dict]) -> list[dict]:
    return [{**r, "label": preannotate(r["text"])} for r in records]


# ---------------------------------------------------------------- formats d'outils
def from_label_studio(tasks: list[dict]) -> list[dict]:
    """Export JSON de Label Studio -> format pivot. On prend la première annotation humaine de chaque
    tâche ; s'il n'y en a pas encore, on prend la pré-annotation (« predictions »)."""
    records = []
    for t in tasks:
        data = t.get("data", {})
        spans = []
        anns = t.get("annotations") or t.get("completions") or t.get("predictions") or []
        if anns:
            for r in anns[0].get("result", []):
                v = r.get("value", {})
                if "start" in v and v.get("labels"):
                    spans.append([v["start"], v["end"], v["labels"][0]])
        records.append({"id": data.get("id", t.get("id")), "text": data.get("text", ""),
                        "lang": data.get("lang", ""), "label": sorted(spans)})
    return records


def to_label_studio(records: list[dict]) -> list[dict]:
    """Format pivot -> tâches Label Studio avec pré-annotations (« predictions ») à corriger."""
    tasks = []
    for r in records:
        result = [{"from_name": "label", "to_name": "text", "type": "labels",
                   "value": {"start": s, "end": e, "text": r["text"][s:e], "labels": [lab]}}
                  for s, e, lab in r.get("label", [])]
        tasks.append({"data": {"id": r.get("id"), "text": r["text"], "lang": r.get("lang", "")},
                      "predictions": [{"model_version": "lexicon-v1", "result": result}]})
    return tasks


def normalize_doccano(record: dict) -> dict:
    """Doccano exporte soit "label": [[s, e, L]], soit "entities": [{"start_offset"...}]."""
    spans = record.get("label")
    if spans is None and "entities" in record:
        spans = [[e["start_offset"], e["end_offset"], e["label"]] for e in record["entities"]]
    return {"id": record.get("id"), "text": record["text"], "lang": record.get("lang", ""),
            "label": sorted([list(s) for s in (spans or [])])}


# ---------------------------------------------------------------- BIO
TOKEN = re.compile(r"\w+|[^\w\s]")


def tokenize(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(), m.start(), m.end()) for m in TOKEN.finditer(text)]


def to_bio(record: dict) -> dict:
    """Chaque mot reçoit B-XXX (début d'entité), I-XXX (suite) ou O (hors entité)."""
    tokens = tokenize(record["text"])
    tags = ["O"] * len(tokens)
    for s, e, lab in record.get("label", []):
        inside = [i for i, (_, ts, te) in enumerate(tokens) if ts < e and te > s]
        for n, i in enumerate(inside):
            tags[i] = ("B-" if n == 0 else "I-") + lab
    return {"id": record.get("id"), "lang": record.get("lang", ""),
            "tokens": [t for t, _, _ in tokens], "ner_tags": tags}


def to_conll(bio_records: list[dict]) -> str:
    blocks = []
    for r in bio_records:
        blocks.append(f"# id = {r['id']} lang = {r['lang']}\n" +
                      "\n".join(f"{t}\t{g}" for t, g in zip(r["tokens"], r["ner_tags"])))
    return "\n\n".join(blocks) + "\n"


# ---------------------------------------------------------------- qualité
def agreement(records_a: list[dict], records_b: list[dict]) -> dict:
    """Compare deux annotations des mêmes textes (A = annotateur 1 ou pré-annotation, B = référence).
    - kappa de Cohen au niveau des mots : accord corrigé du hasard (> 0,8 = très bon accord) ;
    - précision / rappel / F1 au niveau des entités entières (mêmes positions ET même étiquette)."""
    b_by_id = {r["id"]: r for r in records_b}
    tags_a, tags_b, tp, n_a, n_b = [], [], 0, 0, 0
    per_label = {lab: {"tp": 0, "a": 0, "b": 0} for lab in LABELS}
    for ra in records_a:
        rb = b_by_id.get(ra["id"])
        if rb is None:
            continue
        tags_a += to_bio(ra)["ner_tags"]
        tags_b += to_bio(rb)["ner_tags"]
        sa, sb = {tuple(x) for x in ra["label"]}, {tuple(x) for x in rb["label"]}
        tp += len(sa & sb)
        n_a += len(sa)
        n_b += len(sb)
        for lab in LABELS:
            la, lb = {x for x in sa if x[2] == lab}, {x for x in sb if x[2] == lab}
            per_label[lab]["tp"] += len(la & lb)
            per_label[lab]["a"] += len(la)
            per_label[lab]["b"] += len(lb)

    def prf(t, a, b):
        p = t / a if a else 0.0
        r = t / b if b else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}

    kappa = cohen_kappa_score(tags_a, tags_b) if tags_a and len(set(tags_a) | set(tags_b)) > 1 else 1.0
    return {"n_texts": len([r for r in records_a if r["id"] in b_by_id]), "n_tokens": len(tags_a),
            "token_kappa": round(float(kappa), 4), "entity": prf(tp, n_a, n_b),
            "per_label": {lab: prf(v["tp"], v["a"], v["b"]) for lab, v in per_label.items()}}


def stats(records: list[dict]) -> dict:
    by_label = Counter(lab for r in records for _, _, lab in r.get("label", []))
    by_lang = Counter(r.get("lang", "?") for r in records)
    by_lang_label = Counter(f"{r.get('lang', '?')}|{lab}" for r in records for _, _, lab in r.get("label", []))
    surface = Counter((r["text"][s:e].lower(), lab) for r in records for s, e, lab in r.get("label", []))
    return {"n_texts": len(records), "n_entities": sum(by_label.values()), "by_label": dict(by_label),
            "by_lang": dict(by_lang),
            "by_lang_label": [{"lang": k.split("|")[0], "label": k.split("|")[1], "count": v}
                              for k, v in sorted(by_lang_label.items())],
            "top_entities": [{"text": t, "label": lab, "count": c} for (t, lab), c in surface.most_common(15)]}


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, records: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
