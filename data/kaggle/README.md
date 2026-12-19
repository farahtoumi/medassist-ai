# Dataset Kaggle « Disease Symptom Prediction »

Source : https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset

**Sans compte Kaggle** : `python scripts/download_dataset.py`. Le script récupère les mêmes fichiers depuis le dépôt GitHub de l'auteur du dataset (itachi9604/healthcare-chatbot, version figée), ajoute les en-têtes du format Kaggle et écrit les 4 CSV ici.

**Avec le zip Kaggle** : copiez ici `dataset.csv`, `Symptom-severity.csv`, `symptom_Description.csv` et `symptom_precaution.csv`.

Ensuite :

```bash
python scripts/prepare_kaggle.py
python scripts/train_symptoms.py
python scripts/ingest_knowledge.py      # API arrêtée, ou POST /rag/ingest
```

`symptom_translations.json` contient les traductions FR/AR des 94 symptômes propres à ce dataset. Les descriptions et conseils des maladies restent en anglais (ils viennent tels quels du dataset).

Pour revenir aux données de démonstration : `python scripts/generate_demo_data.py`, puis les deux dernières commandes.
