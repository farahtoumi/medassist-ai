"""
Prépare le dataset Kaggle « Disease Symptom Prediction » (option B).

Lien : https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset
Télécharger l'archive, la dézipper et placer ces 4 fichiers dans data/kaggle/ :
    dataset.csv                 (Disease, Symptom_1 ... Symptom_17)
    Symptom-severity.csv        (Symptom, weight)
    symptom_Description.csv     (Disease, Description)
    symptom_precaution.csv      (Disease, Precaution_1 ... Precaution_4)

Le script produit exactement les mêmes fichiers que generate_demo_data.py
(catalog.json + symptoms_dataset.csv + fiches Markdown), donc le reste du projet
fonctionne sans aucune modification.

Points de nettoyage (à expliquer en soutenance) :
  - les noms de symptômes ont des espaces parasites (" skin_rash", "foul_smell_of urine")
    -> on les normalise en snake_case ;
  - les noms de maladies aussi ("Diabetes ", "Hypertension ") -> strip ;
  - le fichier contient énormément de lignes en double (4 920 lignes, mais seulement quelques
    centaines de combinaisons différentes : le script affiche le nombre exact). Si on garde les doublons, la même ligne se retrouve dans le train ET le test,
    et l'accuracy affichée (≈100 %) est trompeuse. On supprime donc les doublons par défaut.

Usage :  python scripts/prepare_kaggle.py [--keep-duplicates]
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = ROOT / "data" / "kaggle"
PROCESSED = ROOT / "data" / "processed"
KNOWLEDGE = ROOT / "data" / "knowledge"

# Symptômes Kaggle qui existent déjà (sous un autre nom) dans le catalogue de démo :
# on réutilise leurs traductions FR/AR.
ALIASES = {
    "continuous_sneezing": "sneezing", "watering_from_eyes": "watering_eyes",
    "pain_behind_the_eyes": "pain_behind_eyes", "blurred_and_distorted_vision": "blurred_vision",
    "fever": "fever",
}

# Traduction des 41 maladies du dataset Kaggle (clé = nom anglais en minuscules, nettoyé).
DISEASE_NAMES = {
    "fungal infection": ("Infection fongique (mycose)", "عدوى فطرية"),
    "allergy": ("Allergie", "حساسية"),
    "gerd": ("Reflux gastro-œsophagien (RGO)", "الارتجاع المعدي المريئي"),
    "chronic cholestasis": ("Cholestase chronique", "الركود الصفراوي المزمن"),
    "drug reaction": ("Réaction médicamenteuse", "تفاعل دوائي"),
    "peptic ulcer diseae": ("Ulcère gastroduodénal", "القرحة الهضمية"),
    "aids": ("SIDA", "الإيدز"),
    "diabetes": ("Diabète", "السكري"),
    "gastroenteritis": ("Gastro-entérite", "التهاب المعدة والأمعاء"),
    "bronchial asthma": ("Asthme bronchique", "الربو القصبي"),
    "hypertension": ("Hypertension artérielle", "ارتفاع ضغط الدم"),
    "migraine": ("Migraine", "الشقيقة"),
    "cervical spondylosis": ("Cervicarthrose", "داء الفقار الرقبي"),
    "paralysis (brain hemorrhage)": ("Paralysie (hémorragie cérébrale)", "شلل (نزيف دماغي)"),
    "jaundice": ("Jaunisse (ictère)", "اليرقان"),
    "malaria": ("Paludisme", "الملاريا"),
    "chicken pox": ("Varicelle", "جدري الماء"),
    "dengue": ("Dengue", "حمى الضنك"),
    "typhoid": ("Fièvre typhoïde", "حمى التيفوئيد"),
    "hepatitis a": ("Hépatite A", "التهاب الكبد أ"),
    "hepatitis b": ("Hépatite B", "التهاب الكبد ب"),
    "hepatitis c": ("Hépatite C", "التهاب الكبد ج"),
    "hepatitis d": ("Hépatite D", "التهاب الكبد د"),
    "hepatitis e": ("Hépatite E", "التهاب الكبد هـ"),
    "alcoholic hepatitis": ("Hépatite alcoolique", "التهاب الكبد الكحولي"),
    "tuberculosis": ("Tuberculose", "السل"),
    "common cold": ("Rhume", "نزلة البرد"),
    "pneumonia": ("Pneumonie", "الالتهاب الرئوي"),
    "dimorphic hemmorhoids(piles)": ("Hémorroïdes", "البواسير"),
    "heart attack": ("Infarctus du myocarde", "نوبة قلبية"),
    "varicose veins": ("Varices", "الدوالي"),
    "hypothyroidism": ("Hypothyroïdie", "قصور الغدة الدرقية"),
    "hyperthyroidism": ("Hyperthyroïdie", "فرط نشاط الغدة الدرقية"),
    "hypoglycemia": ("Hypoglycémie", "نقص سكر الدم"),
    "osteoarthristis": ("Arthrose", "الفصال العظمي"),
    "arthritis": ("Arthrite", "التهاب المفاصل"),
    "(vertigo) paroymsal  positional vertigo": ("Vertige positionnel paroxystique bénin", "الدوار الموضعي الانتيابي الحميد"),
    "acne": ("Acné", "حب الشباب"),
    "urinary tract infection": ("Infection urinaire", "التهاب المسالك البولية"),
    "psoriasis": ("Psoriasis", "الصدفية"),
    "impetigo": ("Impétigo", "القوباء"),
}
HIGH_URGENCY = {"heart attack", "paralysis (brain hemorrhage)", "pneumonia", "tuberculosis", "malaria",
                "dengue", "typhoid", "hypoglycemia", "aids", "hepatitis b", "hepatitis c", "hepatitis d",
                "hepatitis e", "alcoholic hepatitis"}


def norm_symptom(s: str) -> str:
    s = str(s).strip().lower().replace(" ", "_")
    return re.sub(r"_+", "_", s)


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-duplicates", action="store_true")
    parser.add_argument("--kaggle-dir", type=Path, default=KAGGLE, help="dossier des 4 CSV Kaggle")
    parser.add_argument("--out-dir", type=Path, default=PROCESSED, help="où écrire catalog.json et le dataset")
    parser.add_argument("--knowledge-dir", type=Path, default=KNOWLEDGE, help="où écrire les fiches Markdown")
    args = parser.parse_args(argv)
    kaggle, processed, knowledge = args.kaggle_dir, args.out_dir, args.knowledge_dir

    needed = ["dataset.csv", "Symptom-severity.csv", "symptom_Description.csv", "symptom_precaution.csv"]
    missing = [f for f in needed if not (kaggle / f).exists()]
    if missing:
        raise SystemExit(f"Fichiers manquants dans {kaggle} : {missing}\nVoir l'en-tête de ce script.")

    demo_catalog_path = ROOT / "data" / "demo" / "symptoms.json"
    demo_sym = json.loads(demo_catalog_path.read_text(encoding="utf-8"))
    # traductions FR/AR des symptômes propres au dataset Kaggle
    tr_path = ROOT / "data" / "kaggle" / "symptom_translations.json"
    extra_tr = json.loads(tr_path.read_text(encoding="utf-8")) if tr_path.exists() else {}

    raw = pd.read_csv(kaggle / "dataset.csv")
    raw["Disease"] = raw["Disease"].str.strip()
    sym_cols = [c for c in raw.columns if c.startswith("Symptom")]

    # 1) passage au format « une colonne binaire par symptôme »
    records = []
    for _, r in raw.iterrows():
        present = {norm_symptom(v) for v in r[sym_cols] if isinstance(v, str) and v.strip()}
        records.append((r["Disease"], present))
    all_sym = sorted(set().union(*[p for _, p in records]))
    df = pd.DataFrame([{**{"disease": slug(d)}, **{s: int(s in p) for s in all_sym}} for d, p in records])
    n_before = len(df)
    if not args.keep_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    print(f"Lignes : {n_before} -> {len(df)} après suppression des doublons" if not args.keep_duplicates
          else f"Lignes : {n_before} (doublons gardés)")

    # 2) catalogue des symptômes (traductions reprises de la démo quand elles existent)
    severity = pd.read_csv(kaggle / "Symptom-severity.csv")
    severity["Symptom"] = severity["Symptom"].map(norm_symptom)
    weight = dict(zip(severity["Symptom"], severity["weight"]))
    symptoms = {}
    for s in all_sym:
        ref = demo_sym.get(ALIASES.get(s, s)) or extra_tr.get(s)
        if ref:
            symptoms[s] = dict(ref)
        else:
            en = s.replace("_", " ").capitalize()
            symptoms[s] = {"en": en, "fr": en, "ar": en, "translated": False}
        symptoms[s]["severity"] = int(weight.get(s, 0))

    # 3) catalogue des maladies
    desc = pd.read_csv(kaggle / "symptom_Description.csv")
    desc["Disease"] = desc["Disease"].str.strip()
    desc_map = dict(zip(desc["Disease"].str.lower(), desc["Description"]))
    prec = pd.read_csv(kaggle / "symptom_precaution.csv")
    prec["Disease"] = prec["Disease"].str.strip()
    prec_map = {r["Disease"].lower(): [str(v).strip().capitalize() for v in r.iloc[1:] if isinstance(v, str)]
                for _, r in prec.iterrows()}

    diseases = {}
    for name in sorted(raw["Disease"].unique()):
        key = name.lower()
        did = slug(name)
        sub = df[df["disease"] == did][all_sym]
        freq = sub.mean()
        freq = freq[freq > 0].sort_values(ascending=False)
        fr, ar = DISEASE_NAMES.get(key, (name, name))
        d_en = desc_map.get(key, "")
        p_en = prec_map.get(key, [])
        diseases[did] = {
            "id": did, "icd10": "", "urgency": "high" if key in HIGH_URGENCY else "medium",
            "name": {"en": name, "fr": fr, "ar": ar},
            "description": {"en": d_en, "fr": d_en, "ar": d_en},   # descriptions Kaggle en anglais seulement
            "symptoms": {s: round(float(v), 2) for s, v in freq.items()},
            "precautions": {"en": p_en, "fr": p_en, "ar": p_en},
            "specialist": {"en": "General practitioner", "fr": "Médecin généraliste", "ar": "طبيب عام"},
        }

    processed.mkdir(parents=True, exist_ok=True)
    catalog = {"source": "kaggle", "symptoms": symptoms, "diseases": diseases}
    (processed / "catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    df.to_csv(processed / "symptoms_dataset.csv", index=False)

    # 4) fiches pour le RAG (anglais, plus noms FR)
    out = knowledge / "en"
    out.mkdir(parents=True, exist_ok=True)
    for did, d in diseases.items():
        top = ", ".join(symptoms[s]["en"] for s in list(d["symptoms"])[:8])
        adv = "\n".join(f"- {p}" for p in d["precautions"]["en"])
        md = (f"# {d['name']['en']} ({d['name']['fr']})\n\n{d['description']['en']}\n\n"
              f"## Common symptoms\n{top}.\n\n## Precautions\n{adv}\n")
        (out / f"kaggle_{did}.md").write_text(md, encoding="utf-8")

    print(f"Catalogue Kaggle : {len(diseases)} maladies, {len(symptoms)} symptômes "
          f"({sum(1 for s in symptoms.values() if s.get('translated') is False)} sans traduction FR/AR)")
    print("Étape suivante : python scripts/train_symptoms.py puis python scripts/ingest_knowledge.py")


if __name__ == "__main__":
    main()
