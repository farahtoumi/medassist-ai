# Évaluation du retrieval (MedQuAD, questions TREC 2017 LiveQA-Medical)

Fichier généré par `python scripts/evaluate_rag.py`. Protocole détaillé en tête du script.

Corpus : 17908 réponses (16 373 réponses publiques de MedQuAD + 1 535 réponses jugées absentes de la version publique). Pertinence stricte : réponses jugées « incomplète » ou « excellente » (score >= 3), soit 78 questions sur 104 évaluables.

Le moteur de l'application a été choisi en comparant ces résultats : son score est donc légèrement optimiste.

| Moteur | Recall@5 (question originale) | Recall@5 (question résumée) | Success@5 (résumée) | MRR@10 (résumée) |
|---|---|---|---|---|
| BM25 (mots, question + réponse) | 0.317 | 0.438 | 0.744 | 0.622 |
| BM25 (mots, réponse seule) | 0.257 | 0.376 | 0.654 | 0.520 |
| TF-IDF mots 1-2 (question + réponse) | 0.325 | 0.352 | 0.667 | 0.438 |
| TF-IDF caractères 3-5, 4 096 dim. (ancien réglage de l'app) | 0.229 | 0.194 | 0.436 | 0.244 |
| TF-IDF caractères 3-5, vocabulaire complet | 0.388 | 0.315 | 0.628 | 0.424 |
| Hybride RRF (BM25 + TF-IDF caractères) | 0.381 | 0.494 | 0.808 | 0.565 |
| App : hybride BM25 + caractères (hashing 2^20, réglage actuel) | 0.387 | 0.494 | 0.808 | 0.574 |

Résultats complets (pertinence large incluse) : `data/eval/rag_results.json`.

## Détection des questions hors du champ de la base

| Mesure | Valeur |
|---|---|
| Refus, 104 questions LiveQA originales (toutes médicales) | 21.1% |
| Refus, 104 questions LiveQA résumées | 13.5% |
| Calibration FR : questions médicales acceptées / hors sujet acceptées | 100% / 0% |
| Calibration EN : questions médicales acceptées / hors sujet acceptées | 100% / 20% |
| Calibration AR : questions médicales acceptées / hors sujet acceptées | 100% / 0% |

Attention : le jeu de calibration a servi à fixer les seuils, et le seuil anglais (0,16) a été choisi en regardant la courbe ci-dessous, donc sur LiveQA aussi. Ces chiffres sont optimistes ; une mesure sans biais demanderait un troisième jeu de questions, jamais regardé. Une partie des refus LiveQA peut aussi être justifiée : certaines questions n'ont aucune réponse pertinente dans la base.

### Compromis en anglais (questions LiveQA originales / 15 questions hors sujet)

| Seuil | Refus à tort (LiveQA) | Hors sujet accepté |
|---|---|---|
| 0.10 | 6.7% | 73.3% |
| 0.12 | 7.7% | 66.7% |
| 0.14 | 13.5% | 46.7% |
| 0.16 | 21.1% | 20.0% |
| 0.18 | 31.7% | 13.3% |
| 0.20 | 38.5% | 6.7% |
| 0.25 | 61.5% | 0.0% |
