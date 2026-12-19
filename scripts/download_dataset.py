"""
Télécharge le dataset « Disease Symptom Prediction » sans compte Kaggle.

Les fichiers viennent du dépôt GitHub de l'auteur du dataset (itachi9604/healthcare-chatbot),
qui contient les mêmes données que la page Kaggle, mais sans ligne d'en-tête.
Ce script ajoute les en-têtes du format Kaggle et écrit les 4 fichiers dans data/kaggle/.

Usage :  python scripts/download_dataset.py
Ensuite :  python scripts/prepare_kaggle.py  puis  python scripts/train_symptoms.py

Si vous avez téléchargé le zip depuis Kaggle, ce script est inutile : copiez simplement les 4 CSV dans data/kaggle/.
"""
import io
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "kaggle"
# commit fixé : on télécharge toujours exactement la même version (reproductibilité)
BASE = "https://raw.githubusercontent.com/itachi9604/healthcare-chatbot/e4194028a436f6e9beed56bea6f424018734a651"
FILES = {
    "dataset.csv": ("Data/dataset.csv", ["Disease"] + [f"Symptom_{i}" for i in range(1, 18)]),
    "Symptom-severity.csv": ("MasterData/Symptom_severity.csv", ["Symptom", "weight"]),
    "symptom_Description.csv": ("MasterData/symptom_Description.csv", ["Disease", "Description"]),
    "symptom_precaution.csv": ("MasterData/symptom_precaution.csv",
                               ["Disease", "Precaution_1", "Precaution_2", "Precaution_3", "Precaution_4"]),
}


def fetch(path: str) -> str:
    with urllib.request.urlopen(f"{BASE}/{path}", timeout=60) as r:
        return r.read().decode("utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (path, columns) in FILES.items():
        df = pd.read_csv(io.StringIO(fetch(path)), header=None, names=columns)
        df = df.dropna(how="all")                 # le fichier commence par une ligne vide
        df.to_csv(OUT / name, index=False)
        print(f"{name:26s} {len(df):5d} lignes")
    print(f"Fichiers écrits dans {OUT}")


if __name__ == "__main__":
    main()
