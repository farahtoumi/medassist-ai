"""
Génère les données de démonstration de MedAssist-AI (option A).

Ce script crée, à partir des fichiers de data/demo/ :
  1. data/processed/catalog.json          -> symptômes + maladies (FR/EN/AR)
  2. data/processed/symptoms_dataset.csv  -> patients synthétiques (pour le Module 2)
  3. data/knowledge/<langue>/*.md         -> fiches médicales (pour le Module 1, RAG)
  4. data/annotation/raw_texts.jsonl      -> phrases à annoter (pour le Module 3)

Les patients sont SYNTHÉTIQUES : chaque maladie a une probabilité pour chacun
de ses symptômes (diseases.json). On tire au hasard selon ces probabilités,
puis on ajoute un peu de bruit (symptômes sans rapport) pour que le problème
ne soit pas trivial. C'est suffisant pour démontrer la chaîne complète ;
pour des résultats réalistes on passe au dataset Kaggle (option B,
voir scripts/prepare_kaggle.py).

Usage :  python scripts/generate_demo_data.py [--per-disease 150] [--seed 42]
"""
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "data" / "demo"
PROCESSED = Path(os.environ.get("PROCESSED_DIR") or ROOT / "data" / "processed")
KNOWLEDGE = ROOT / "data" / "knowledge"
ANNOTATION = ROOT / "data" / "annotation"
LANGS = ["fr", "en", "ar"]

# Âge moyen et saison (mois les plus fréquents) par maladie, pour rendre le dashboard plus parlant.
# Ce sont des tendances générales, pas des statistiques réelles.
PROFILE = {
    "common_cold": (30, [11, 12, 1, 2, 3]), "influenza": (35, [12, 1, 2]),
    "covid19": (40, None), "pneumonia": (60, [11, 12, 1, 2]), "asthma": (25, [3, 4, 5, 9, 10]),
    "gastroenteritis": (25, [6, 7, 8, 12, 1]), "urinary_tract_infection": (38, None),
    "migraine": (33, None), "hypertension": (58, None), "diabetes_type2": (55, None),
    "allergic_rhinitis": (27, [3, 4, 5, 6]), "malaria": (30, [7, 8, 9, 10]),
    "typhoid": (24, [6, 7, 8, 9]), "dengue": (28, [8, 9, 10, 11]),
    "iron_deficiency_anemia": (30, None), "hepatitis_a": (18, [7, 8, 9, 10]),
    "atopic_dermatitis": (15, [11, 12, 1, 2]),
}
FEMALE_RATIO = {"urinary_tract_infection": 0.8, "iron_deficiency_anemia": 0.7, "migraine": 0.7}
REGIONS = ["Nord", "Centre", "Sud", "Cap Bon", "Sahel"]


def build_catalog():
    symptoms = json.loads((DEMO / "symptoms.json").read_text(encoding="utf-8"))
    diseases = json.loads((DEMO / "diseases.json").read_text(encoding="utf-8"))
    catalog = {
        "source": "demo",
        "symptoms": symptoms,
        "diseases": {d["id"]: d for d in diseases},
    }
    PROCESSED.mkdir(parents=True, exist_ok=True)
    (PROCESSED / "catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    return catalog


def synthesize_patients(catalog, per_disease, seed):
    rng = np.random.default_rng(seed)
    all_symptoms = list(catalog["symptoms"])
    rows = []
    for did, d in catalog["diseases"].items():
        mean_age, months = PROFILE.get(did, (35, None))
        for _ in range(per_disease):
            present = {s for s, p in d["symptoms"].items() if rng.random() < p}
            # au moins 2 symptômes de la maladie : un patient sans symptôme ne consulte pas
            while len(present) < 2:
                present.add(rng.choice(list(d["symptoms"])))
            # bruit : chaque autre symptôme a 3 % de chance d'apparaître
            for s in all_symptoms:
                if s not in d["symptoms"] and rng.random() < 0.03:
                    present.add(s)
            age = int(np.clip(rng.normal(mean_age, 12), 1, 95))
            sex = "F" if rng.random() < FEMALE_RATIO.get(did, 0.5) else "M"
            month = int(rng.choice(months)) if months and rng.random() < 0.7 else int(rng.integers(1, 13))
            row = {"disease": did, "age": age, "sex": sex, "month": month, "region": str(rng.choice(REGIONS))}
            row.update({s: int(s in present) for s in all_symptoms})
            rows.append(row)
    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    df.to_csv(PROCESSED / "symptoms_dataset.csv", index=False)
    return df


def write_knowledge(catalog):
    """Une fiche Markdown par maladie et par langue + les thèmes généraux."""
    titles = {
        "fr": ("Symptômes fréquents", "Conseils", "Spécialiste", "Code CIM-10"),
        "en": ("Common symptoms", "Advice", "Specialist", "ICD-10 code"),
        "ar": ("الأعراض الشائعة", "نصائح", "الاختصاص", "رمز التصنيف الدولي ICD-10"),
    }
    for lang in LANGS:
        folder = KNOWLEDGE / lang
        folder.mkdir(parents=True, exist_ok=True)
        t_sym, t_adv, t_spe, t_icd = titles[lang]
        for did, d in catalog["diseases"].items():
            main = sorted(d["symptoms"], key=d["symptoms"].get, reverse=True)
            sep = "، " if lang == "ar" else ", "
            sym_txt = sep.join(catalog["symptoms"][s][lang] for s in main)
            adv = "\n".join(f"- {p}" for p in d["precautions"][lang])
            md = (f"# {d['name'][lang]}\n\n{d['description'][lang]}\n\n"
                  f"**{t_icd}** : {d['icd10']}\n\n## {t_sym}\n{sym_txt}.\n\n"
                  f"## {t_adv}\n{adv}\n\n**{t_spe}** : {d['specialist'][lang]}\n")
            (folder / f"{did}.md").write_text(md, encoding="utf-8")
        for topic in json.loads((DEMO / "general_topics.json").read_text(encoding="utf-8")):
            md = f"# {topic['title'][lang]}\n\n{topic['text'][lang]}\n"
            (folder / f"general_{topic['id']}.md").write_text(md, encoding="utf-8")


# Phrases courtes de type « note de consultation », dans les trois langues.
ANNOTATION_TEXTS = [
    ("fr", "Patient de 45 ans, fièvre élevée et toux depuis trois jours, suspicion de pneumonie."),
    ("fr", "La patiente se plaint de brûlures en urinant ; on prescrit de l'amoxicilline après ECBU."),
    ("fr", "Diabète de type 2 connu, traité par metformine, soif excessive ces derniers jours."),
    ("fr", "Crise d'asthme avec sifflement respiratoire, soulagée par le salbutamol."),
    ("fr", "Enfant avec diarrhée et vomissements, risque de déshydratation, SRO conseillé."),
    ("fr", "Maux de tête pulsatiles et nausées, tableau compatible avec une migraine."),
    ("fr", "Grippe probable : frissons, douleurs musculaires et fatigue ; paracétamol si besoin."),
    ("fr", "Hypertension artérielle mal contrôlée, vertiges et vision floue."),
    ("fr", "Peau jaune et urines foncées après un voyage, on recherche une hépatite A."),
    ("fr", "Démangeaisons et peau sèche aux plis des coudes, eczéma probable."),
    ("en", "Fever, chills and sweating after a trip to Africa; malaria must be ruled out."),
    ("en", "The patient reports sneezing and watery eyes every spring, consistent with allergic rhinitis."),
    ("en", "Persistent fatigue and pale skin; blood test shows iron-deficiency anemia."),
    ("en", "Loss of smell and cough for two days, COVID-19 test requested."),
    ("en", "High fever with joint pain and skin rash, dengue suspected; avoid ibuprofen."),
    ("en", "Burning urination and frequent urination, urinary tract infection treated with antibiotics."),
    ("en", "Shortness of breath and wheezing at night, asthma controlled with salbutamol."),
    ("en", "Headache and dizziness, blood pressure 165/100, hypertension confirmed."),
    ("en", "Abdominal pain and high fever for a week, typhoid fever is possible."),
    ("en", "Type 2 diabetes managed with metformin and insulin."),
    ("ar", "مريض يعاني من حمى شديدة وسعال منذ ثلاثة أيام مع اشتباه في الالتهاب الرئوي."),
    ("ar", "تشكو المريضة من حرقة عند التبول وتم وصف أموكسيسيلين."),
    ("ar", "صداع وغثيان وحساسية للضوء، الأعراض متوافقة مع الشقيقة."),
    ("ar", "طفل يعاني من إسهال وتقيؤ مع خطر الجفاف."),
    ("ar", "مريض السكري من النوع الثاني يتناول ميتفورمين ويشكو من عطش شديد."),
    ("ar", "نوبة ربو مع ضيق التنفس تحسنت بعد سالبوتامول."),
    ("ar", "حمى وقشعريرة وتعرق بعد السفر، يجب استبعاد الملاريا."),
    ("ar", "اصفرار الجلد وبول داكن، يشتبه في التهاب الكبد أ."),
    ("ar", "تعب وشحوب البشرة بسبب فقر الدم، ينصح بالحديد بعد استشارة الطبيب."),
    ("ar", "صداع ودوخة مع ارتفاع ضغط الدم، يتناول المريض الأسبرين بدون وصفة."),
]


def write_annotation_texts():
    ANNOTATION.mkdir(parents=True, exist_ok=True)
    with open(ANNOTATION / "raw_texts.jsonl", "w", encoding="utf-8") as f:
        for i, (lang, text) in enumerate(ANNOTATION_TEXTS, start=1):
            f.write(json.dumps({"id": i, "lang": lang, "text": text}, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-disease", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)

    catalog = build_catalog()
    df = synthesize_patients(catalog, args.per_disease, args.seed)
    write_knowledge(catalog)
    write_annotation_texts()
    n_docs = sum(1 for _ in KNOWLEDGE.rglob("*.md"))
    print(f"Catalogue : {len(catalog['diseases'])} maladies, {len(catalog['symptoms'])} symptômes")
    print(f"Dataset   : {len(df)} patients -> {PROCESSED / 'symptoms_dataset.csv'}")
    print(f"Fiches    : {n_docs} fichiers Markdown -> {KNOWLEDGE}")
    print(f"Annotation: {len(ANNOTATION_TEXTS)} phrases -> {ANNOTATION / 'raw_texts.jsonl'}")


if __name__ == "__main__":
    main()
