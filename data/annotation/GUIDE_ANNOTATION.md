# Guide d'annotation MedAssist-AI

Trois étiquettes, identiques en français, anglais et arabe.

| Étiquette | Ce qu'on annote | Exemples |
|---|---|---|
| `DISEASE` | Nom d'une maladie ou d'un diagnostic | pneumonie, type 2 diabetes, الملاريا |
| `SYMPTOM` | Signe ou plainte du patient | fièvre élevée, shortness of breath, صداع |
| `DRUG` | Médicament, classe de médicaments ou traitement | paracétamol, antibiotics, سالبوتامول |

## Règles

1. **Le plus long groupe qui a un sens médical.** « fièvre élevée » est un seul `SYMPTOM`, pas « fièvre » seul.
2. **Pas les mots autour.** Dans « l'amoxicilline », on annote « amoxicilline » sans « l' ».
3. **Arabe : on inclut l'article ال** quand il fait partie du nom (« الملاريا »), mais pas les préfixes و / ب / ل (« والملاريا » → on annote « الملاريا »).
4. **Négations : on annote quand même** (« pas de fièvre » → « fièvre » = `SYMPTOM`). La négation sera traitée dans une étape ultérieure.
5. **Valeurs et doses : non annotées** (« 165/100 », « 500 mg »).
6. En cas de doute, ajouter un commentaire dans l'outil plutôt que d'inventer une règle.

## Procédure

1. `python scripts/annotation_tools.py preannotate` crée les fichiers pré-annotés.
2. **Doccano** : créer un projet *Sequence Labeling*, créer les 3 étiquettes, importer `preannotated_doccano.jsonl` (format JSONL, colonne `label`).
   **Label Studio** : créer un projet, coller `label_studio_config.xml` dans *Labeling Interface*, importer `preannotated_labelstudio.json`.
3. Corriger chaque phrase (ajouter les entités oubliées, supprimer les fausses).
4. Exporter (Doccano : JSONL ; Label Studio : JSON).
5. `python scripts/annotation_tools.py to-bio <export>` produit le fichier BIO.
6. Qualité : faire annoter le même fichier par deux personnes, puis
   `python scripts/annotation_tools.py agreement A.jsonl B.jsonl`.
   On vise un kappa supérieur à 0,8. Comparer la pré-annotation à la version corrigée donne aussi la précision et le rappel du dictionnaire.
