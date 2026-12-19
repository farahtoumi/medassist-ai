"""Test du convertisseur Kaggle sur un mini-fichier au même format que le vrai dataset."""
import importlib.util
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    spec = importlib.util.spec_from_file_location("prepare_kaggle", ROOT / "scripts" / "prepare_kaggle.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_prepare_kaggle(tmp_path):
    k = tmp_path / "kaggle"
    k.mkdir()
    rows = [["Malaria", " chills", " high_fever", " sweating"]] * 3 + \
           [["Diabetes ", " fatigue", " polyuria", " excessive_hunger"]] * 2 + \
           [["Common Cold", " continuous_sneezing", " cough", " runny_nose"]]
    pd.DataFrame(rows, columns=["Disease", "Symptom_1", "Symptom_2", "Symptom_3"]).to_csv(k / "dataset.csv", index=False)
    pd.DataFrame({"Symptom": ["chills", "high_fever", "sweating", "fatigue", "polyuria", "excessive_hunger",
                              "continuous_sneezing", "cough", "runny_nose"], "weight": [3, 7, 3, 4, 4, 4, 4, 4, 5]}
                 ).to_csv(k / "Symptom-severity.csv", index=False)
    pd.DataFrame({"Disease": ["Malaria", "Diabetes ", "Common Cold"], "Description": ["A", "B", "C"]}
                 ).to_csv(k / "symptom_Description.csv", index=False)
    pd.DataFrame({"Disease": ["Malaria", "Diabetes ", "Common Cold"], "Precaution_1": ["x", "y", "z"]}
                 ).to_csv(k / "symptom_precaution.csv", index=False)

    out, know = tmp_path / "processed", tmp_path / "knowledge"
    load_script().main(["--kaggle-dir", str(k), "--out-dir", str(out), "--knowledge-dir", str(know)])

    df = pd.read_csv(out / "symptoms_dataset.csv")
    assert len(df) == 3                                   # doublons supprimés
    cat = json.loads((out / "catalog.json").read_text(encoding="utf-8"))
    assert cat["diseases"]["diabetes"]["name"]["fr"] == "Diabète"         # nom nettoyé et traduit
    assert cat["symptoms"]["continuous_sneezing"]["ar"] == "عطاس"           # traduction reprise de la démo
    assert cat["symptoms"]["polyuria"]["fr"] == "Urines abondantes (polyurie)"   # traduction Kaggle dédiée
    assert (know / "en" / "kaggle_malaria.md").exists()
