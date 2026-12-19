"""Accès au catalogue (symptômes + maladies) et aux règles d'urgence (« red flags »)."""
import json
import re
from functools import lru_cache

from .config import settings
from .i18n import normalize


@lru_cache
def load_catalog() -> dict:
    if not settings.catalog_path.exists():
        raise FileNotFoundError(
            f"{settings.catalog_path} introuvable. Lancez d'abord : python scripts/generate_demo_data.py")
    return json.loads(settings.catalog_path.read_text(encoding="utf-8"))


@lru_cache
def load_red_flags() -> dict:
    return json.loads((settings.data_dir / "demo" / "red_flags.json").read_text(encoding="utf-8"))


def label(kind: str, key: str, lang: str) -> str:
    """Nom affichable d'un symptôme (kind='symptoms') ou d'une maladie (kind='diseases')."""
    item = load_catalog()[kind].get(key)
    if item is None:
        return key
    names = item if kind == "symptoms" else item["name"]
    return names.get(lang) or names.get("en") or key


@lru_cache
def _symptom_patterns():
    """Liste (motif normalisé, clé) triée du plus long au plus court, toutes langues confondues."""
    pairs = []
    for key, names in load_catalog()["symptoms"].items():
        variants = {key.replace("_", " ")}
        variants.update(v for k, v in names.items() if k in ("fr", "en", "ar"))
        for v in variants:
            v = normalize(re.sub(r"\(.*?\)", "", v))
            if len(v) >= 3:
                pairs.append((v, key))
    # synonymes du langage courant (« mal au ventre », « سخانة » ...), seulement pour les clés connues
    syn_path = settings.data_dir / "demo" / "symptom_synonyms.json"
    if syn_path.exists():
        aliases = {"sneezing": "continuous_sneezing", "watering_eyes": "watering_from_eyes",
                   "pain_behind_eyes": "pain_behind_the_eyes", "blurred_vision": "blurred_and_distorted_vision"}
        known = load_catalog()["symptoms"]
        for key, words in json.loads(syn_path.read_text(encoding="utf-8")).items():
            target = key if key in known else aliases.get(key)
            if target in known:
                pairs.extend((normalize(w), target) for w in words)
    return sorted(pairs, key=lambda p: -len(p[0]))


def extract_symptoms(text: str) -> list[str]:
    """Repère les symptômes cités dans un texte libre (FR/EN/AR) par correspondance de dictionnaire.
    Méthode volontairement simple et explicable ; le Module 3 (annotation) prépare les données
    pour la remplacer plus tard par un vrai modèle NER."""
    t = f" {normalize(text)} "
    found = []
    for pattern, key in _symptom_patterns():
        # frontière de mot ; en arabe on tolère les préfixes collés (و، ب، ال ...)
        if re.search(rf"(?<![\w]){re.escape(pattern)}(?![\w])", t) or (
                re.search(r"[\u0600-\u06FF]", pattern) and pattern in t):
            if key not in found:
                found.append(key)
            t = t.replace(pattern, " ")       # évite que « fièvre » soit recompté dans « fièvre élevée »
    return found


def check_red_flags(symptoms: list[str] | None = None, text: str = "", lang: str = "fr") -> list[str]:
    """Renvoie les messages d'alerte déclenchés (règles sur symptômes + mots-clés dans le texte)."""
    rf = load_red_flags()
    alerts = []
    s = set(symptoms or [])
    for rule in rf["symptom_rules"]:
        if set(rule.get("all", [])) <= s and (not rule.get("any") or s & set(rule["any"])):
            alerts.append(rule["message"].get(lang, rule["message"]["en"]))
    if text:
        t = normalize(text)
        for kw_lang, kws in rf["text_keywords"].items():
            if any(normalize(k) in t for k in kws):
                alerts.append(rf["emergency_message"].get(lang, rf["emergency_message"]["en"]))
                break
    return alerts
