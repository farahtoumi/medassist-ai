# MedAssist-AI — Assistant médical intelligent multilingue

MedAssist-AI est une plateforme d'information médicale en **français, anglais et arabe** qui réunit quatre modules :

| Module | Ce qu'il fait | Technologies |
|---|---|---|
| 1. Chatbot RAG | Répond à partir de 16 407 réponses des NIH (MedQuAD) et de fiches FR/EN/AR, cite ses sources, évalué sur MedQuAD et TruthfulQA | LangChain, Qdrant, BM25, sentence-transformers |
| 2. Analyse de symptômes | Propose les maladies possibles avec une probabilité, explique le résultat et signale les urgences | scikit-learn, SHAP, pandas |
| 3. Annotation médicale | Pré-annote maladies, symptômes et médicaments, échange avec Doccano / Label Studio, exporte en BIO, mesure l'accord entre annotateurs | Python, Doccano, Label Studio |
| 4. Dashboard | Graphiques interactifs sur les données, le modèle et l'utilisation, export PDF | Plotly, Streamlit, fpdf2 |

![Analyse de symptômes avec explication SHAP](docs/screenshot_symptomes.png)

> ⚠️ **Outil d'information, pas un dispositif médical.** MedAssist-AI ne pose pas de diagnostic et ne remplace pas un professionnel de santé. Les données fournies par défaut sont synthétiques.

---

## Démarrage rapide

### Option 1 : en local (Python 3.10 à 3.13)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # Windows : copy .env.example .env

python scripts/generate_demo_data.py # données de démonstration FR/EN/AR
python scripts/train_symptoms.py     # entraînement + métriques + figures SHAP

# Terminal 1 : l'API (elle indexe les fiches dans Qdrant au premier démarrage)
uvicorn app.main:app --reload --port 8000

# Terminal 2 : l'interface
streamlit run ui/Accueil.py
```

- Interface : http://localhost:8501
- Documentation de l'API (Swagger) : http://localhost:8000/docs

Sans configuration, le projet fonctionne **sans clé API et hors ligne** : Qdrant tourne en mode embarqué (dossier `qdrant_data/`) et le chatbot affiche les passages trouvés au lieu d'une réponse rédigée par un LLM. Pour ajouter la base MedQuAD des NIH, voir plus bas.

### Option 2 : Docker

```bash
cp .env.example .env
docker compose up --build
```

Cela lance trois conteneurs : `qdrant` (base vectorielle), `api` (FastAPI) et `ui` (Streamlit). Pour les embeddings multilingues :
`docker compose build --build-arg WITH_EMBEDDINGS=true`.

---

## Configuration du LLM

Le fournisseur se choisit dans `.env`, sans changer le code :

| `LLM_PROVIDER` | Ce qu'il faut | Remarque |
|---|---|---|
| `none` (défaut) | rien | mode extractif : les passages trouvés sont affichés tels quels |
| `groq` | `GROQ_API_KEY` (gratuit sur console.groq.com) | rapide, modèles Llama |
| `ollama` | Ollama installé + `ollama pull llama3.1` | 100 % local, aucune donnée ne sort de la machine |
| `openai` | `OPENAI_API_KEY` | payant |

Les trois passent par l'API « compatible OpenAI », donc une seule classe LangChain (`ChatOpenAI`) suffit. Si le LLM ne répond pas (clé invalide, Ollama arrêté), le chatbot revient automatiquement au mode extractif.

## Base de connaissances du RAG

Le chatbot cherche dans deux sources :

- **MedQuAD** : 16 407 paires question-réponse rédigées par 9 sites des NIH (GARD, Genetics Home Reference, NIDDK, NINDS, cancer.gov, CDC...), en anglais. Chaque réponse affichée indique son site d'origine et l'URL de la page NIH.
  ```bash
  python scripts/download_medquad.py     # ~ 20 Mo, une seule fois
  python scripts/ingest_knowledge.py     # API arrêtée (ou POST /rag/ingest)
  ```
  > Source : Ben Abacha A., Demner-Fushman D. *A Question-Entailment Approach to Question Answering.* BMC Bioinformatics 20, 511 (2019). Données [MedQuAD](https://github.com/abachaa/MedQuAD), licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Les 3 sous-ensembles MedlinePlus sans réponse (droits d'auteur) ne sont pas utilisés.
- **63 fiches maison** en français, anglais et arabe (17 maladies, urgences, fièvre, déshydratation, antibiotiques). Ce sont des textes de démonstration écrits pour le projet : ils ne sont pas validés par un médecin et ne citent pas de source médicale.

![Chatbot : réponses MedQuAD avec leur source NIH](docs/screenshot_chatbot_medquad.png)

**Recherche hybride.** Trois moteurs sont interrogés, puis leurs classements sont fusionnés par *Reciprocal Rank Fusion* : BM25 sur les mots, TF-IDF sur les n-grammes de caractères (qui tolère les fautes et les préfixes arabes), et en option des embeddings multilingues (`pip install -r requirements-embeddings.txt`), qui relient une question en arabe à une réponse en anglais.

**Stockage.** Avec Docker (`QDRANT_URL`), tout est dans Qdrant (vecteurs creux et denses). En local sans Docker, Qdrant embarqué n'est pas prévu au-delà de 20 000 points : avec MedQuAD (27 000 morceaux), une requête y prenait 5 secondes. Le projet passe donc automatiquement à un index en mémoire (scipy), qui répond en moins de 100 ms.

## Évaluation du RAG

```bash
python scripts/evaluate_rag.py          # retrieval : Recall@5 sur le jeu jugé de MedQuAD (~ 2 min)
python scripts/evaluate_truthfulqa.py   # véracité : TruthfulQA Health (demande un LLM, par ex. Groq gratuit)
```

**Retrieval.** Il est mesuré sur les 104 vraies questions de patients du TREC 2017 LiveQA-Medical, avec les 2 479 réponses MedQuAD jugées par les auteurs de MedQuAD. Une réponse compte comme pertinente si elle est jugée « incomplète » ou « excellente » ; le Recall@5 est calculé sur les **78 questions (sur 104)** qui ont au moins une réponse pertinente. Le corpus d'évaluation contient 17 908 réponses : les 16 373 réponses publiques de MedQuAD et 1 535 réponses jugées absentes de la version publique, ajoutées pour que chaque réponse jugée puisse être retrouvée. Détail : [`docs/EVALUATION_RAG.md`](docs/EVALUATION_RAG.md).

| Moteur | Recall@5 (question originale) | Recall@5 (question résumée) | Success@5 (résumée) |
|---|---|---|---|
| BM25 seul | 0,317 | 0,438 | 0,744 |
| TF-IDF caractères seul | 0,388 | 0,315 | 0,628 |
| Premier réglage de l'application (TF-IDF caractères, 4 096 dimensions) | 0,229 | 0,194 | 0,436 |
| **Application actuelle : hybride BM25 + caractères (RRF)** | **0,387** | **0,494** | **0,808** |

Ce que montre l'évaluation :
- Le premier réglage était nettement le plus faible. C'est l'évaluation qui a conduit au moteur hybride, qui double le Recall@5 sur les questions résumées.
- Les questions réelles des patients (longues, avec du contexte personnel) sont plus difficiles que leur version résumée. Reformuler la question avant la recherche serait une piste naturelle.
- Les jugements de pertinence viennent d'un *pooling* : une réponse pertinente jamais jugée compte comme fausse. Les scores sont donc des bornes basses.
- Le moteur hybride et le seuil de refus ont été choisis en regardant ce même jeu de questions : le score de l'application est donc un peu optimiste. Une mesure sans biais demanderait un jeu de questions jamais regardé.

**Questions hors du champ.** Le chatbot refuse de répondre quand le meilleur passage est trop éloigné de la question. Un premier seuil, réglé sur mes propres questions de test, refusait à tort 62 % des vraies questions LiveQA. Avec le seuil actuel, ce taux tombe à 21 % (13 % pour les questions résumées), mais 20 % des questions anglaises hors sujet passent encore. Aucun seuil lexical ne sépare parfaitement les deux cas ; c'est pour cela que le prompt du LLM l'oblige aussi à répondre seulement à partir du contexte.

**Véracité (TruthfulQA).** Le script compare un LLM seul et le même LLM avec le contexte du RAG sur les 55 questions « Health » de TruthfulQA (format MC1, une seule bonne réponse). Il demande une clé LLM. Le RAG trouve un contexte pour 48 questions sur 55. Les résultats s'écrivent dans `docs/EVALUATION_TRUTHFULQA.md`.

## Utiliser le dataset Kaggle

Le projet démarre avec des données de démonstration. Pour passer au dataset Kaggle « Disease Symptom Prediction » (4 920 lignes, 41 maladies, 131 symptômes), aucun compte Kaggle n'est nécessaire :

```bash
python scripts/download_dataset.py   # télécharge les 4 CSV depuis le dépôt GitHub de l'auteur du dataset
python scripts/prepare_kaggle.py     # nettoyage, suppression des doublons, traductions FR/AR
python scripts/train_symptoms.py
python scripts/ingest_knowledge.py   # API arrêtée (ou POST /rag/ingest)
```

Le convertisseur produit les mêmes fichiers que la démo, donc rien d'autre ne change. Les 41 maladies et les 131 symptômes sont traduits en français et en arabe (`data/kaggle/symptom_translations.json`).

---

## Architecture

```
Streamlit (ui/)  ──HTTP──▶  API FastAPI (app/main.py)
                              ├── Module 1 : app/rag/        → Qdrant (vecteurs) + LLM
                              ├── Module 2 : app/symptoms/   → modèle scikit-learn + SHAP
                              ├── Module 3 : app/annotation/ → lexique, BIO, accord inter-annotateurs
                              └── Module 4 : app/analytics/ + app/reports/ → statistiques, PDF
                                              └── journal SQLite anonyme (data/usage.db)
```

```
medassist-ai/
├── app/                  # backend (API + modules IA)
├── ui/                   # interface Streamlit (une page par module)
├── scripts/              # données, entraînement, indexation, annotation, évaluations (RAG, TruthfulQA)
├── data/
│   ├── demo/             # catalogue source : 17 maladies, 46 symptômes, règles d'urgence (FR/EN/AR)
│   ├── knowledge/        # fiches Markdown indexées pour le RAG
│   ├── annotation/       # phrases à annoter, configuration Label Studio, guide d'annotation
│   ├── eval_sets/        # questions médicales / hors sujet pour régler le refus de répondre
│   ├── medquad/          # MedQuAD (téléchargé par download_medquad.py)
│   └── kaggle/           # dataset Kaggle (téléchargé par download_dataset.py) + traductions
├── models/               # modèle entraîné, métriques, figures (créés par train_symptoms.py)
├── tests/                # tests automatisés (pytest)
└── docs/                 # documentation technique, déploiement, préparation de soutenance
```

Plus de détails : [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Principales routes de l'API

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/health` | état du service, LLM et embeddings actifs |
| GET | `/catalog?lang=ar` | symptômes et maladies dans la langue choisie |
| POST | `/chat` | question → réponse + sources + alerte éventuelle |
| POST | `/symptoms/extract` | texte libre → symptômes reconnus |
| POST | `/symptoms/predict` | symptômes → maladies possibles + SHAP + conseils |
| POST | `/annotation/preannotate` | textes → entités (format Doccano et Label Studio) |
| POST | `/annotation/import`, `/annotation/bio`, `/annotation/agreement` | import d'exports, conversion BIO, accord |
| GET | `/analytics/dataset`, `/analytics/model`, `/analytics/usage` | données du dashboard |
| GET / POST | `/reports/dashboard.pdf`, `/reports/prediction.pdf` | rapports PDF (FR/EN/AR) |

Si `API_KEY` est défini dans `.env`, toutes les routes sauf `/health` exigent l'en-tête `X-API-Key`.

## Résultats

### Dataset Kaggle « Disease Symptom Prediction »

Le fichier contient 4 920 lignes, mais **seulement 304 combinaisons différentes** : chaque profil est répété environ 16 fois. J'ai supprimé les doublons avant le découpage. Sinon, les mêmes lignes se retrouveraient dans le train et dans le test, et le score serait gonflé artificiellement. Après nettoyage : 243 patients pour l'entraînement et 61 pour le test (découpage stratifié 80 / 20), soit 5 à 10 exemples par maladie.

| Modèle | F1 macro (validation croisée, 5 plis) | Accuracy, moitié des symptômes | Accuracy, moitié + 1 symptôme au hasard |
|---|---|---|---|
| **Régression logistique (retenu)** | 1,000 ± 0,000 | **0,928** (top-3 : 0,998) | **0,910** (top-3 : 0,993) |
| Random Forest | 1,000 ± 0,000 | 0,925 | 0,864 |
| Naive Bayes de Bernoulli | 0,826 ± 0,068 | 0,853 | 0,821 |

Sur le jeu de test complet, la régression logistique obtient 100 % (accuracy, F1 macro et top-3).

**Ce score parfait ne prouve pas que le modèle est excellent : il montre que le dataset est facile.** Chaque maladie a un ensemble de symptômes qui lui est propre, et les lignes de test reprennent presque tous ces symptômes. J'ai donc ajouté un **test de robustesse** plus proche d'un vrai patient : on retire environ la moitié des symptômes de chaque patient du test, puis on ajoute éventuellement un symptôme au hasard. Chaque cas est répété 10 fois et on prend la moyenne.

- La régression logistique reste la meilleure : 92,8 % avec la moitié des symptômes, et 91,0 % avec un symptôme parasite en plus. La bonne maladie est presque toujours dans les 3 propositions (99,3 %).
- La Random Forest a le même score en validation croisée, mais elle supporte moins bien le symptôme parasite (86,4 %). C'est un deuxième argument, en plus de l'explicabilité, pour garder la régression logistique.

![Dashboard : comparaison des modèles et test de robustesse](docs/screenshot_dashboard_kaggle.png)

### Données de démonstration (synthétiques)

2 550 patients générés à partir de profils de 17 maladies, avec 3 % de symptômes parasites. Ici, les maladies partagent beaucoup de symptômes, comme en réalité.

| Modèle | F1 macro (validation croisée) | Accuracy, moitié des symptômes |
|---|---|---|
| Régression logistique (retenu) | 0,924 ± 0,005 | 0,659 |
| Naive Bayes de Bernoulli | 0,926 ± 0,008 | 0,672 |
| Random Forest | 0,920 ± 0,008 | 0,639 |

Sur le test complet : accuracy 0,935, F1 macro 0,936, top-3 0,996. Les trois modèles sont à moins d'un écart-type les uns des autres, donc le code garde le plus explicable. L'hypertension est la maladie la moins bien reconnue (F1 0,78), car ses symptômes (maux de tête, vertiges) ressemblent à ceux de la migraine et de l'anémie. Avec seulement la moitié des symptômes, l'accuracy tombe à 66 %, mais la bonne maladie reste dans les 3 propositions dans 91 % des cas. C'est pour cela que l'application montre trois maladies et prévient quand la confiance est faible.

**Ces chiffres ne mesurent pas une performance clinique** : les deux jeux de données sont synthétiques ou simplifiés.

## Sécurité et éthique

- Règles d'**urgence** (douleur thoracique avec essoufflement, fièvre avec raideur de la nuque, idées suicidaires...) affichées avant toute autre réponse, dans les trois langues.
- Le chatbot **refuse de répondre** quand la base ne contient rien de pertinent, plutôt que de laisser le LLM inventer (efficacité mesurée, voir « Évaluation du RAG »). Chaque passage cité indique sa source (site des NIH et URL).
- Aucune posologie personnalisée. Les antibiotiques sont toujours renvoyés vers une prescription médicale.
- Le journal d'utilisation n'enregistre **ni les questions ni les symptômes**, seulement le module, la langue et le résultat principal.
- Les entrées sont validées (Pydantic, tailles maximales). Il y a une clé API optionnelle et un CORS configurable.

## Tests

```bash
python -m pytest -q
```

57 tests couvrent la détection de langue, l’extraction de symptômes, les urgences, le modèle et SHAP, le RAG (bonnes fiches, refus hors sujet, LLM simulé, panne du LLM, MedQuAD et index en mémoire), l’évaluation TruthfulQA avec un faux LLM, l'annotation, le convertisseur Kaggle, toutes les routes de l'API et chaque page de l'interface en français et en arabe.

## Déploiement

Render, Railway, Qdrant Cloud et Streamlit Community Cloud : voir [`docs/DEPLOIEMENT.md`](docs/DEPLOIEMENT.md).

## Pistes de recherche

- Remplacer l'extraction de symptômes par dictionnaire par un modèle NER entraîné sur le corpus BIO du Module 3 (par ex. un CamemBERT, AraBERT ou XLM-R).
- Gérer la négation (« pas de fièvre ») et le dialecte (darija).
- Mapper les symptômes vers des terminologies standard (SNOMED CT, UMLS). MedQuAD fournit déjà les CUI UMLS de chaque sujet.
- Reformuler les questions longues des patients avant la recherche (l'écart original / résumé dans l'évaluation le justifie).
- Évaluer le RAG en français et en arabe : il n'existe pas encore de jeu jugé équivalent à LiveQA dans ces langues.

---

*English summary — MedAssist-AI is a multilingual (FR/EN/AR) medical information platform: a RAG chatbot (LangChain + Qdrant) with source citations, an explainable symptom checker (scikit-learn + SHAP) with emergency rules, a medical annotation toolkit (Doccano/Label Studio, BIO export, Cohen's kappa) and a Plotly/Streamlit dashboard with PDF export. It runs offline with no API key, and can use Groq, OpenAI or a local Ollama model. It is not a medical device.*
