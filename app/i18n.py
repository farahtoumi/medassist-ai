"""Outils multilingues : détection de langue, normalisation du texte, messages de l'interface."""
import re
import unicodedata

LANGS = ("fr", "en", "ar")
ARABIC = re.compile(r"[\u0600-\u06FF]")
FR_HINTS = {"je", "j'ai", "le", "la", "les", "des", "une", "un", "et", "est", "mal", "fièvre", "tête",
            "depuis", "avec", "pour", "quoi", "comment", "quels", "quelle", "est-ce", "qu'est-ce", "du",
            "mon", "ma", "mes", "pas", "très", "aux", "dans", "ventre", "toux", "symptômes"}
EN_HINTS = {"i", "the", "is", "and", "have", "my", "what", "how", "with", "for", "pain", "since",
            "fever", "headache", "symptoms", "are", "of", "do", "does", "should", "when", "cough"}


def detect_language(text: str, default: str = "fr") -> str:
    """Heuristique simple et rapide : écriture arabe -> ar ; sinon on compte les mots-outils FR/EN."""
    if not text:
        return default
    if len(ARABIC.findall(text)) >= max(2, len(text) // 10):
        return "ar"
    words = re.findall(r"[\w'-]+", text.lower())
    fr = sum(w in FR_HINTS for w in words) + 2 * len(re.findall(r"[éèêàùçôî]", text.lower()))
    en = sum(w in EN_HINTS for w in words)
    if fr == en:
        return default
    return "fr" if fr > en else "en"


def normalize(text: str) -> str:
    """Minuscules, sans accents latins, sans tashkeel arabe, espaces simples.
    Sert à comparer « Fièvre » et « fievre », ou « حُمى » et « حمى »."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[\u064B-\u0652\u0640]", "", text)          # diacritiques et tatweel arabes
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ة", "ه").replace("ى", "ي")
    text = text.replace("_", " ").replace("’", "'")
    return re.sub(r"\s+", " ", text).strip()


DISCLAIMER = {
    "fr": "MedAssist-AI est un outil d'information et d'aide à la réflexion. Il ne remplace pas un médecin "
          "et ne pose pas de diagnostic.",
    "en": "MedAssist-AI is an information tool. It does not replace a doctor and does not provide a diagnosis.",
    "ar": "MedAssist-AI أداة للمعلومات فقط، ولا يغني عن الطبيب ولا يقدم تشخيصًا.",
}

URGENCY_LABEL = {
    "low": {"fr": "Faible", "en": "Low", "ar": "منخفضة"},
    "medium": {"fr": "Modérée", "en": "Moderate", "ar": "متوسطة"},
    "high": {"fr": "Élevée", "en": "High", "ar": "مرتفعة"},
}

LOW_CONFIDENCE = {
    "fr": "Les symptômes saisis ne permettent pas de distinguer clairement une maladie. "
          "Ajoutez d'autres symptômes ou consultez un médecin.",
    "en": "The symptoms entered do not clearly point to one disease. Add more symptoms or see a doctor.",
    "ar": "الأعراض المدخلة لا تشير بوضوح إلى مرض واحد. أضف أعراضًا أخرى أو استشر الطبيب.",
}

NO_CONTEXT = {
    "fr": "Je n'ai pas trouvé d'information fiable sur ce sujet dans la base de connaissances. "
          "Je préfère ne pas répondre plutôt que d'inventer : posez la question à un professionnel de santé.",
    "en": "I could not find reliable information on this topic in the knowledge base. "
          "Rather than guess, please ask a health professional.",
    "ar": "لم أجد معلومات موثوقة حول هذا الموضوع في قاعدة المعرفة. بدلًا من التخمين، يرجى سؤال مختص في الصحة.",
}
