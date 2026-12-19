"""Tests du chatbot RAG (retrieval, refus hors sujet, urgence, chaîne LangChain avec un faux LLM)."""
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.rag import chain, vectorstore


@pytest.mark.parametrize("question, expected", [
    ("Quels sont les symptômes du paludisme ?", "malaria"),
    ("Les antibiotiques marchent-ils contre la grippe ?", "general_antibiotics"),
    ("what is dengue", "dengue"),
    ("ما هي أعراض السكري؟", "diabetes_type2"),
    ("كيف أعالج الجفاف", "general_dehydration"),
])
def test_retrieval_finds_right_sheet(question, expected):
    hits = chain.retrieve(question, chain.detect_language(question), k=4)
    # la fiche peut venir de la démo (« malaria ») ou du dataset Kaggle (« kaggle_malaria »)
    assert hits and any(h["doc_id"] in (expected, f"kaggle_{expected}") for h in hits[:2])


@pytest.mark.parametrize("question", ["quelle est la capitale de la France", "comment réparer mon vélo"])
def test_off_topic_is_refused(question):
    r = chain.answer(question)
    assert r["sources"] == []
    assert "pas trouvé" in r["answer"]


def test_emergency_message_first():
    r = chain.answer("J'ai une douleur thoracique et je n'arrive pas à respirer")
    assert r["emergency"] and r["answer"].startswith("⚠️")


def test_llm_chain_uses_context(monkeypatch):
    fake = FakeListChatModel(responses=["Le paludisme donne de la fièvre et des frissons [1]."])
    monkeypatch.setattr(chain, "get_llm", lambda: fake)
    r = chain.answer("Quels sont les symptômes du paludisme ?", lang="fr")
    assert r["mode"] == "llm" and "[1]" in r["answer"] and r["sources"]


def test_llm_failure_falls_back_to_extractive(monkeypatch):
    class BrokenLLM(FakeListChatModel):
        def _generate(self, *args, **kwargs):
            raise ConnectionError("serveur éteint")

    monkeypatch.setattr(chain, "get_llm", lambda: BrokenLLM(responses=["x"]))
    r = chain.answer("what is dengue")
    assert r["mode"] == "extractive" and r["sources"]


def test_index_count():
    assert vectorstore.count() > 100


def test_word_guard():
    assert chain._shares_a_word("symptômes du paludisme", "# Paludisme\nFièvre élevée")
    assert not chain._shares_a_word("comment réparer mon vélo", "# Migraine\nMaux de tête")
