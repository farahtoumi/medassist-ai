# Documentation technique

## 1. Vue d'ensemble

```
Utilisateur → Interface Streamlit → API FastAPI → Modules IA → Qdrant / modèle ML / LLM → Réponse → Dashboard
```

L'interface ne contient aucune logique métier : elle appelle l'API en HTTP. On peut donc remplacer Streamlit par un frontend React sans toucher au backend.

| Dossier | Rôle |
|---|---|
| `app/config.py` | lecture du fichier `.env` (fournisseur LLM, Qdrant, clé API...) |
| `app/i18n.py` | détection de langue, normalisation (accents, tashkeel arabe), messages communs |
| `app/catalog.py` | catalogue symptômes/maladies, extraction de symptômes dans un texte, règles d'urgence |
| `app/rag/` | embeddings, base vectorielle Qdrant, choix du LLM, chaîne RAG |
| `app/symptoms/model.py` | entraînement, sélection du modèle, prédiction, SHAP |
| `app/annotation/core.py` | pré-annotation, formats Doccano / Label Studio, BIO, accord inter-annotateurs |
| `app/analytics/stats.py` | statistiques du dashboard |
| `app/reports/pdf.py` | rapports PDF trilingues |
| `app/db.py` | journal d'utilisation anonyme (SQLite) |
| `app/main.py` | routes REST |

## 2. Données

**Catalogue** (`data/demo/`). C'est la source unique : 17 maladies (avec leur code CIM-10, leur niveau d'urgence et leur spécialiste) et 46 symptômes, chacun traduit en FR, EN et AR. S'y ajoutent des synonymes du langage courant (« mal au ventre », « سخانة ») et les règles d'urgence.

**Patients synthétiques.** Pour chaque maladie, chaque symptôme a une probabilité d'apparition (par ex. 0,9 pour la fièvre élevée dans le paludisme). On tire 150 patients par maladie selon ces probabilités, puis on ajoute 3 % de bruit (des symptômes sans rapport). Sans bruit, le problème serait trop facile et les scores n'auraient pas de sens.

**Format pivot.** `catalog.json` + `symptoms_dataset.csv` (une colonne binaire par symptôme). La démo et le convertisseur Kaggle produisent ce même format, donc le reste du code ne dépend pas de la source.

## 3. Module 1 : RAG

1. **Sources.** Il y a deux sources : MedQuAD (16 407 réponses des NIH, CC BY 4.0, téléchargées par `download_medquad.py`) et 63 fiches maison en FR/EN/AR. Chaque passage garde son origine et son URL, qui sont affichées avec la réponse.
2. **Découpage.** Les fiches maison sont coupées par section (`##`), et chaque morceau garde le titre de la fiche. Les réponses MedQuAD sont coupées en morceaux d'environ 1 200 caractères aux limites de phrase, chacun précédé de sa question. Mettre la question avec la réponse améliore le Recall@5 (0,438 contre 0,376 avec BM25, sur les questions résumées).
3. **Représentations.** BM25 sur les mots et TF-IDF sur les n-grammes de caractères (3 à 5), en vecteurs creux avec le *hashing trick* (2^20 dimensions). Seuls les poids IDF sont sauvegardés. En option, s'ajoutent des embeddings denses multilingues (sentence-transformers).
4. **Fusion.** Chaque moteur renvoie ses 30 meilleurs passages, puis on calcule pour chaque passage la somme de 1 / (60 + rang). Les scores bruts des moteurs ne sont pas comparables entre eux, leurs rangs si.
5. **Stockage.** Avec Qdrant serveur ou Cloud, chaque point a des vecteurs nommés `bm25`, `chars` (et `dense`). En mode embarqué au-delà de 20 000 morceaux, un index en mémoire (scipy) prend le relais. C'est la même méthode, mais une requête prend 0,1 seconde au lieu de 5.
6. **Refus de répondre.** On utilise le cosinus TF-IDF des caractères du meilleur passage (comparable d'une requête à l'autre), avec un seuil par langue, plus une condition : un mot important de la question doit apparaître dans le passage. La courbe de compromis et ses limites sont dans `EVALUATION_RAG.md`.
7. **Génération.** Une chaîne LangChain (`prompt | llm | parser`) reçoit les passages numérotés. Le prompt impose de répondre seulement à partir du contexte, de citer [n], de ne donner ni diagnostic ni dose, et de répondre dans la langue de la question.
8. **Urgences.** Les mots-clés d'urgence (dans les trois langues) sont vérifiés avant tout, et l'alerte est placée en tête de la réponse.
9. **Évaluation.** `evaluate_rag.py` mesure le Recall@5, le Success@5 et le MRR@10 sur les jugements LiveQA de MedQuAD, ainsi que les refus. `evaluate_truthfulqa.py` compare un LLM seul et le LLM avec le RAG sur TruthfulQA Health.

## 4. Module 2 : analyse de symptômes

- **Entrée.** Un vecteur binaire de 46 symptômes. Le texte libre passe d'abord par `extract_symptoms` (dictionnaire, correspondance la plus longue d'abord, insensible aux accents).
- **Modèles comparés.** Régression logistique, Random Forest et Naive Bayes de Bernoulli, en validation croisée stratifiée à 5 plis sur le train, avec le F1 macro comme mesure.
- **Règle de sélection.** On garde le meilleur F1 moyen. Mais si d'autres modèles sont à moins d'un écart-type, la différence n'est pas significative, et on prend le plus explicable (régression logistique, puis Naive Bayes, puis Random Forest).
- **Évaluation.** Sur un test de 20 % jamais vu, on mesure l'accuracy, le F1 macro et la top-3 accuracy. La top-3 compte car l'application montre trois maladies. Le modèle livré est ensuite ré-entraîné sur toutes les données, et les métriques affichées restent celles du test.
- **SHAP.** On utilise `LinearExplainer` pour la régression logistique (valeurs exactes), `TreeExplainer` pour la forêt et un explainer générique sinon. Pour une prédiction, on montre les 8 contributions les plus fortes vers la maladie la plus probable, y compris les symptômes **absents** (par ex. l'absence de toux rend la grippe moins probable).
- **Test de robustesse.** Un score parfait sur le test peut venir d'un problème trop facile. Pour chaque patient du test, on garde seulement la moitié de ses symptômes environ, puis on ajoute éventuellement un symptôme au hasard. On répète 10 fois et on mesure de nouveau, pour les trois modèles.
- **Faible confiance.** Si la meilleure probabilité est sous 35 % ou si moins de 2 symptômes sont saisis, un message invite à compléter ou à consulter.

## 5. Module 3 : annotation

- **Étiquettes** : `DISEASE`, `SYMPTOM`, `DRUG`. Le guide est dans `data/annotation/GUIDE_ANNOTATION.md`.
- **Pré-annotation.** Elle utilise un lexique construit à partir du catalogue, des synonymes et de `lexicon_extra.json`. La recherche se fait sur le texte normalisé, avec une table qui renvoie chaque caractère normalisé à sa position d'origine, pour que les positions soient justes même avec les accents. En arabe, un préfixe collé (و، ب، ل) est accepté.
- **Formats.** Doccano (JSONL, `label` ou `entities`) et Label Studio (JSON, `annotations` ou `predictions`) sont convertis vers un format pivot, puis vers BIO (CoNLL et JSONL).
- **Qualité.** Le kappa de Cohen est calculé au niveau des mots (accord corrigé du hasard). La précision, le rappel et le F1 sont calculés sur les entités exactes, par étiquette. En comparant la pré-annotation à la version corrigée par un humain, on mesure aussi la qualité du dictionnaire.

## 6. Module 4 : dashboard et rapports

- Les **données** sont affichées par maladie, par fréquence des symptômes, en co-occurrence, par âge, par saison et par région (ces trois derniers seulement pour la démo).
- Le **modèle** est présenté par la comparaison en validation croisée, le F1 par maladie, la matrice de confusion et l'importance SHAP globale.
- L'**utilisation** est décrite par module, par langue, par jour, avec les alertes d'urgence et le temps de réponse.
- Les **PDF** sont faits avec fpdf2, la police DejaVu Sans (incluse) et HarfBuzz pour l'arabe. Les graphiques des PDF arabes gardent des libellés anglais, car matplotlib ne sait pas mettre en forme l'écriture arabe.

## 7. Limites connues

- Les données sont synthétiques : les scores mesurent la cohérence de la chaîne, pas une performance clinique.
- L'extraction de symptômes par dictionnaire ne gère ni la négation (« pas de fièvre ») ni les fautes de frappe.
- Sans embeddings denses, la recherche ne traverse pas les langues : une question en français ne trouve pas les réponses MedQuAD, qui sont en anglais.
- Le refus de répondre reste imparfait : 21 % des vraies questions LiveQA sont refusées, et 20 % des questions anglaises hors sujet sont acceptées.
- Les 63 fiches maison ne sont pas validées médicalement. MedQuAD n'est disponible qu'en anglais.
- Le dataset Kaggle n'a ses descriptions et conseils qu'en anglais. Les noms des 41 maladies et des 131 symptômes sont traduits, mais pas les textes longs.
- Dans le dataset Kaggle, chaque maladie a un ensemble de symptômes presque exclusif, d'où le score de 100 % sur le test complet. Le test de robustesse donne une image plus réaliste (91 % avec la moitié des symptômes et un symptôme parasite).
