# Une seule image pour l'API et l'interface (commande différente dans docker-compose.yml).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# Embeddings multilingues (sentence-transformers + PyTorch CPU) : docker compose build --build-arg WITH_EMBEDDINGS=true
ARG WITH_EMBEDDINGS=false
# Jeu de données : demo (par défaut) ou kaggle (les 4 CSV doivent être dans data/kaggle/)
ARG DATASET=demo
# Base MedQuAD (16 407 réponses des NIH) : ~ 500 Mo de RAM en plus -> désactivée par défaut (offres gratuites)
ARG WITH_MEDQUAD=false

COPY requirements.txt requirements-embeddings.txt ./
RUN pip install -r requirements.txt \
 && if [ "$WITH_EMBEDDINGS" = "true" ]; then \
      pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements-embeddings.txt; \
    fi

COPY . .
# Données, modèle et figures préparés dès la construction de l'image
RUN python scripts/generate_demo_data.py \
 && if [ "$DATASET" = "kaggle" ]; then \
      [ -f data/kaggle/dataset.csv ] || python scripts/download_dataset.py; \
      python scripts/prepare_kaggle.py; \
    fi \
 && python scripts/train_symptoms.py \
 && if [ "$WITH_MEDQUAD" = "true" ]; then python scripts/download_medquad.py; fi

RUN useradd --create-home medassist && chown -R medassist /app
USER medassist

EXPOSE 8000 8501
# $PORT est fourni par Render / Railway ; 8000 en local
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
