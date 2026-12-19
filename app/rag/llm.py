"""
Choix du modèle de langage (LLM_PROVIDER dans .env).

OpenAI, Groq et Ollama exposent tous une API « compatible OpenAI ». On utilise donc une seule
classe LangChain (ChatOpenAI) en changeant simplement l'adresse du serveur. Changer de fournisseur
= changer deux lignes du fichier .env, sans toucher au code.

LLM_PROVIDER=none -> aucun LLM : le chatbot répond en citant les passages trouvés (mode extractif).
"""
from langchain_core.language_models import BaseChatModel

from ..config import settings

DEFAULT_MODELS = {"openai": "gpt-4o-mini", "groq": "llama-3.3-70b-versatile", "ollama": "llama3.1"}


def get_llm() -> BaseChatModel | None:
    provider = settings.llm_provider
    if provider in ("", "none"):
        return None
    from langchain_openai import ChatOpenAI

    model = settings.llm_model or DEFAULT_MODELS.get(provider, "")
    common = {"model": model, "temperature": settings.llm_temperature, "timeout": 60, "max_retries": 1}
    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY manquant dans .env")
        return ChatOpenAI(api_key=settings.openai_api_key, **common)
    if provider == "groq":
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY manquant dans .env")
        return ChatOpenAI(api_key=settings.groq_api_key, base_url="https://api.groq.com/openai/v1", **common)
    if provider == "ollama":
        return ChatOpenAI(api_key="ollama", base_url=settings.ollama_base_url.rstrip("/") + "/v1", **common)
    raise ValueError(f"LLM_PROVIDER inconnu : {provider} (attendu : none, openai, groq, ollama)")


def describe() -> dict:
    provider = settings.llm_provider or "none"
    return {"provider": provider,
            "model": None if provider == "none" else (settings.llm_model or DEFAULT_MODELS.get(provider))}
