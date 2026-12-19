"""Configuration centrale, lue depuis les variables d'environnement (fichier .env)."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


@dataclass(frozen=True)
class Settings:
    # --- LLM : none | openai | groq | ollama ---
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "none").lower())
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL"))
    llm_temperature: float = field(default_factory=lambda: float(_env("LLM_TEMPERATURE", "0.2")))
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY"))
    groq_api_key: str = field(default_factory=lambda: _env("GROQ_API_KEY"))
    ollama_base_url: str = field(default_factory=lambda: _env("OLLAMA_BASE_URL", "http://localhost:11434"))

    # --- Embeddings : auto | sentence-transformers | tfidf ---
    embedding_backend: str = field(default_factory=lambda: _env("EMBEDDING_BACKEND", "auto").lower())
    embedding_model: str = field(default_factory=lambda: _env(
        "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"))

    # MedQuAD dans la base de connaissances (s'il a été téléchargé) : 1 = oui, 0 = non
    include_medquad: bool = field(default_factory=lambda: _env("INCLUDE_MEDQUAD", "1") != "0")

    # --- Qdrant : URL vide = mode local embarqué (dossier qdrant_data/) ---
    qdrant_url: str = field(default_factory=lambda: _env("QDRANT_URL"))
    qdrant_api_key: str = field(default_factory=lambda: _env("QDRANT_API_KEY"))
    qdrant_path: str = field(default_factory=lambda: _env("QDRANT_PATH", str(ROOT / "qdrant_data")))
    qdrant_collection: str = field(default_factory=lambda: _env("QDRANT_COLLECTION", "medassist_knowledge"))

    # --- API ---
    api_key: str = field(default_factory=lambda: _env("API_KEY"))          # vide = pas d'authentification
    cors_origins: str = field(default_factory=lambda: _env("CORS_ORIGINS", "*"))

    # --- Chemins ---
    data_dir: Path = ROOT / "data"
    knowledge_dir: Path = ROOT / "data" / "knowledge"
    processed_dir: Path = field(default_factory=lambda: Path(_env("PROCESSED_DIR", str(ROOT / "data" / "processed"))))
    models_dir: Path = field(default_factory=lambda: Path(_env("MODELS_DIR", str(ROOT / "models"))))
    db_path: Path = field(default_factory=lambda: Path(_env("DB_PATH", str(ROOT / "data" / "usage.db"))))

    @property
    def catalog_path(self) -> Path:
        return self.processed_dir / "catalog.json"

    @property
    def dataset_path(self) -> Path:
        return self.processed_dir / "symptoms_dataset.csv"


settings = Settings()
