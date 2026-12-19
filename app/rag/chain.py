"""
Chatbot médical RAG (Module 1).

Étapes pour chaque question :
  1. détecter la langue (FR/EN/AR) ;
  2. vérifier les signes d'urgence (red flags) -> message d'alerte en tête de réponse ;
  3. retrouver les passages les plus proches dans Qdrant (retrieval) ;
  4. générer la réponse avec le LLM à partir de ces passages seulement (generation),
     ou, sans LLM, renvoyer les passages eux-mêmes (mode extractif) ;
  5. toujours citer les sources et rappeler que l'outil ne remplace pas un médecin.
"""
import logging
import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from ..catalog import check_red_flags
from ..i18n import DISCLAIMER, NO_CONTEXT, detect_language
from . import vectorstore
from .embeddings import STOPWORDS, get_dense
from ..i18n import normalize
from .llm import get_llm

log = logging.getLogger(__name__)

LANG_NAME = {"fr": "French", "en": "English", "ar": "Arabic (Modern Standard Arabic)"}

SYSTEM_PROMPT = """You are MedAssist-AI, a careful medical information assistant.
Rules:
- Answer ONLY with information found in the CONTEXT below. If the context does not contain the answer, say so clearly.
- Cite the passages you use with their number in square brackets, e.g. [1] or [2].
- Never give a diagnosis and never give personalised medicine doses; refer to the leaflet, a pharmacist or a doctor.
- If something sounds urgent, tell the person to contact emergency services.
- Be clear and short (max ~180 words), use simple words.
- Always answer in {language}, even if the context is in another language.

CONTEXT:
{context}"""

INTRO = {
    "fr": "Voici les informations trouvées dans la base de connaissances :",
    "en": "Here is what the knowledge base says:",
    "ar": "إليك المعلومات الموجودة في قاعدة المعرفة:",
}
LLM_ERROR = {
    "fr": "(Le modèle de langage n'a pas répondu, j'affiche directement les passages trouvés.)",
    "en": "(The language model did not respond, showing the retrieved passages instead.)",
    "ar": "(لم يستجب النموذج اللغوي، نعرض المقاطع التي تم العثور عليها مباشرة.)",
}


# Seuil, par langue de la question, sur le cosinus TF-IDF des caractères du meilleur passage (entre 0 et 1,
# comparable d'une requête à l'autre, contrairement au score RRF qui ne dépend que des rangs).
# Premier réglage (0,25 en anglais) fait sur mes propres questions de test : il refusait à tort 62 % des
# vraies questions de patients du jeu LiveQA. Seuil anglais choisi ensuite sur la courbe compromis
# « refus à tort (LiveQA) / hors sujet accepté » de docs/EVALUATION_RAG.md. Aucun seuil ne sépare
# parfaitement les deux : c'est une limite de la recherche lexicale, le LLM sert de second filtre.
MIN_CHAR_SCORE = {"en": 0.16, "fr": 0.18, "ar": 0.15}


def _shares_a_word(question: str, text: str) -> bool:
    """Au moins un mot porteur de sens de la question (4 lettres ou plus, hors mots vides) se retrouve
    dans le passage, en comparant les 5 premières lettres (« symptômes » ~ « symptome »).
    Garde-fou : des n-grammes de caractères communs par hasard ne suffisent pas."""
    words = [w for w in re.findall(r"\w+", normalize(question)) if len(w) >= 4 and w not in STOPWORDS]
    doc = normalize(text)
    return any(w[:5] in doc for w in words)


def retrieve(question: str, lang: str, k: int = 4) -> list[dict]:
    """Recherche dans la langue de la question, puis dans toute la base si rien de pertinent.
    Avec les embeddings multilingues, on cherche directement dans toutes les langues."""
    threshold = MIN_CHAR_SCORE.get(lang, 0.2)

    def relevant(hits):
        return bool(hits) and (
            # avec un vecteur dense, une question en arabe peut trouver une fiche anglaise sans mot commun
            get_dense() is not None or
            (hits[0]["char_score"] >= threshold and _shares_a_word(question, hits[0]["text"])))

    if get_dense() is not None:
        hits = vectorstore.search(question, k=k)
        return hits if relevant(hits) else []
    hits = vectorstore.search(question, k=k, lang=lang)
    if not relevant(hits):
        hits = vectorstore.search(question, k=k)
    return hits if relevant(hits) else []


def _format_context(hits: list[dict]) -> str:
    return "\n\n".join(f"[{i}] ({h.get('origin') or h['source']})\n{h['text']}" for i, h in enumerate(hits, start=1))


def _extractive_answer(hits: list[dict], lang: str) -> str:
    """Sans LLM : on affiche les meilleurs passages, mis en forme (titre de la fiche — section, puis le texte)."""
    blocks = [INTRO[lang]]
    for i, h in enumerate(hits[:3], start=1):
        lines = [ln.strip() for ln in h["text"].splitlines() if ln.strip()]
        title = re.sub(r"^#+\s*", "", lines[0]) if lines else h["title"]
        section = ""
        if len(lines) > 1 and lines[1].startswith("## "):
            section = " — " + lines[1][3:]
            lines = lines[1:]
        body = "\n\n".join(lines[1:])
        if len(body) > 900:                 # les réponses MedQuAD peuvent être longues
            body = body[:900].rsplit(" ", 1)[0] + " […]"
        src = f"\n\n*{h.get('origin', '')}*" + (f" — {h['url']}" if h.get("url") else "")
        blocks.append(f"**[{i}] {title}{section}**\n\n{body}{src}")
    return "\n\n".join(blocks)


def answer(question: str, lang: str | None = None, k: int = 4, history: list[dict] | None = None) -> dict:
    lang = lang if lang in ("fr", "en", "ar") else detect_language(question)
    alerts = check_red_flags(text=question, lang=lang)
    hits = retrieve(question, lang, k)
    mode = "extractive"

    if not hits:
        text = NO_CONTEXT[lang]
    else:
        llm = None
        try:
            llm = get_llm()
        except ValueError as exc:
            log.warning("LLM non configuré : %s", exc)
        if llm is None:
            text = _extractive_answer(hits, lang)
        else:
            messages = [("system", SYSTEM_PROMPT)]
            for turn in (history or [])[-4:]:                       # un peu de mémoire de conversation
                if turn.get("role") in ("user", "assistant") and turn.get("content"):
                    messages.append(("human" if turn["role"] == "user" else "ai", turn["content"][:1500]))
            messages.append(("human", "{question}"))
            try:
                chain = ChatPromptTemplate.from_messages(messages) | llm | StrOutputParser()   # chaîne LangChain (LCEL)
                text = chain.invoke({"language": LANG_NAME[lang], "context": _format_context(hits),
                                     "question": question})
                mode = "llm"
            except Exception:   # clé invalide, serveur Ollama éteint, quota... -> on ne bloque pas l'utilisateur
                log.exception("Erreur LLM")
                text = f"{_extractive_answer(hits, lang)}\n\n{LLM_ERROR[lang]}"

    if alerts:
        text = "\n".join(dict.fromkeys(alerts)) + "\n\n" + text
    return {
        "answer": text,
        "lang": lang,
        "mode": mode,
        "emergency": bool(alerts),
        "sources": [{"n": i, "title": h["title"], "source": h["source"], "lang": h["lang"], "score": h["score"],
                     "char_score": h["char_score"], "origin": h.get("origin", ""), "url": h.get("url", ""),
                     "excerpt": re.sub(r"^#+\s*", "", h["text"], flags=re.M)[:300]}
                    for i, h in enumerate(hits, start=1)],
        "disclaimer": DISCLAIMER[lang],
    }
