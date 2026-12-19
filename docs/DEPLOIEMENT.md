# Mettre MedAssist-AI en ligne

Le chemin le plus simple et gratuit est **Render**, qui héberge l'API et l'interface. Le fichier `render.yaml` du projet crée les deux services en une fois. Il faut seulement un compte GitHub et un compte Render (on peut se connecter à Render avec GitHub).

## Étape 1 : mettre le code sur GitHub

```bash
git init
git add .
git commit -m "MedAssist-AI"
git branch -M main
git remote add origin https://github.com/VOTRE_NOM/medassist-ai.git
git push -u origin main
```

Le `.gitignore` empêche de publier le `.env` (vos clés), `.venv`, les modèles et les données téléchargées.

## Étape 2 : créer les services sur Render

1. Sur https://dashboard.render.com : **New → Blueprint**, puis choisissez le dépôt `medassist-ai`.
2. Render lit `render.yaml` et propose deux services : `medassist-api` et `medassist-ui`. Il demande les valeurs marquées « sync: false » :
   - `GROQ_API_KEY` : votre clé Groq (facultatif, laisser vide pour le mode sans LLM) ;
   - `QDRANT_URL` et `QDRANT_API_KEY` : laisser vide (Qdrant embarqué), ou voir l'étape 4 ;
   - `API_URL` (pour l'interface) : laisser vide pour l'instant.
3. Cliquez sur **Apply**. La première construction prend 5 à 10 minutes. Elle télécharge le dataset Kaggle et entraîne le modèle.
4. Quand `medassist-api` est prêt, copiez son adresse (par exemple `https://medassist-api-xxxx.onrender.com`).
5. Ouvrez `medassist-api` → **Environment** et copiez la valeur de `API_KEY` générée.
6. Ouvrez `medassist-ui` → **Environment** et renseignez :
   - `API_URL` = l'adresse de l'API (sans `/` à la fin) ;
   - `API_KEY` = la valeur copiée.
   Enregistrez : l'interface redémarre.
7. Ouvrez l'adresse de `medassist-ui` : c'est le lien à mettre dans votre CV.

Pour vérifier, ouvrez `https://<adresse-api>/health` dans le navigateur.

**À savoir sur l'offre gratuite :**
- Les services s'endorment après 15 minutes sans visite. La première ouverture peut prendre une minute ; c'est normal.
- La mémoire est limitée à 512 Mo. MedQuAD demande environ 500 Mo de plus, donc il est désactivé en ligne (`INCLUDE_MEDQUAD=0`). Le chatbot en ligne utilise les fiches locales et celles du dataset Kaggle. Pour avoir MedQuAD en ligne, il faut une offre payante (2 Go) ou l'étape 4.

## Étape 3 (facultative) : interface sur Streamlit Community Cloud

C'est une alternative gratuite à `medassist-ui` sur Render :

1. https://share.streamlit.io → **Create app** → choisissez le dépôt ; fichier principal : `ui/Accueil.py`.
2. **Advanced settings → Secrets** :
   ```toml
   API_URL = "https://medassist-api-xxxx.onrender.com"
   API_KEY = "la valeur de API_KEY de l'API"
   ```

## Étape 4 (facultative) : MedQuAD et Qdrant Cloud en ligne

- **MedQuAD en ligne** : passez `medassist-api` sur une offre d'au moins 1 Go de RAM, puis mettez `INCLUDE_MEDQUAD=1` et `MEDQUAD_AUTO_DOWNLOAD=1`. Au démarrage, l'API télécharge MedQuAD et l'indexe (environ 1 minute).
- **Qdrant Cloud** : créez un cluster gratuit sur https://cloud.qdrant.io, puis renseignez `QDRANT_URL` et `QDRANT_API_KEY` dans `medassist-api`. L'index est alors stocké chez Qdrant au lieu de la mémoire de l'API.

## Docker sur votre machine (avec MedQuAD dans Qdrant)

```bash
docker compose up --build
```

L'image de l'API télécharge MedQuAD pendant la construction, et l'indexe dans le conteneur Qdrant au premier démarrage (1 à 2 minutes).

## Vercel

Vercel n'héberge pas d'application Streamlit (il sert des sites statiques et des fonctions serverless). Il ne devient utile que si l'interface est réécrite en React. L'API REST est déjà prête pour cela : toutes les routes sont décrites dans `/docs`.
