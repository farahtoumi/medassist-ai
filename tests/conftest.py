"""Configuration des tests : base Qdrant et journal SQLite isolés dans un dossier temporaire."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_tmp = tempfile.mkdtemp(prefix="medassist_tests_")
os.environ["QDRANT_PATH"] = str(Path(_tmp) / "qdrant")
os.environ["QDRANT_URL"] = ""
os.environ["DB_PATH"] = str(Path(_tmp) / "usage.db")
os.environ["LLM_PROVIDER"] = "none"
# les tests utilisent toujours les données de démo, dans un dossier à part :
# ils ne touchent ni au modèle ni aux données (démo ou Kaggle) de l'utilisateur
os.environ["INCLUDE_MEDQUAD"] = "0"      # tests rapides : MedQuAD est testé à part (test_medquad.py)
os.environ["PROCESSED_DIR"] = str(Path(_tmp) / "processed")
os.environ["MODELS_DIR"] = str(Path(_tmp) / "models")
os.environ["API_KEY"] = ""
os.environ.setdefault("EMBEDDING_BACKEND", "tfidf")
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def prepared_data():
    """Données de démo + modèle + index, créés une seule fois pour toute la session de tests."""
    import subprocess

    subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_demo_data.py")], check=True,
                   capture_output=True)
    from app.rag import vectorstore
    from app.symptoms.model import load_predictor

    load_predictor()
    vectorstore.ingest()
    yield
