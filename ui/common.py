"""Éléments partagés par toutes les pages Streamlit : appel de l'API, langue, textes de l'interface."""
import os

import requests
import streamlit as st



def _setting(name: str, default: str = "") -> str:
    """Variable d'environnement, ou secret Streamlit Community Cloud (st.secrets)."""
    value = os.getenv(name)
    if value:
        return value
    try:
        return str(st.secrets.get(name, default))
    except Exception:          # pas de fichier secrets.toml : cas normal en local
        return default


API_URL = _setting("API_URL", "http://localhost:8000").rstrip("/")
API_KEY = _setting("API_KEY", "")
LANG_NAMES = {"fr": "Français", "en": "English", "ar": "العربية"}
COLORS = {"blue": "#3F6198", "navy": "#1F2B47", "orange": "#D9824A", "green": "#5E8C6A", "light": "#C9D7EA",
          "red": "#B84A3E"}

TXT = {
    "app_title": {"fr": "MedAssist-AI", "en": "MedAssist-AI", "ar": "MedAssist-AI"},
    "tagline": {"fr": "Assistant médical intelligent multilingue", "en": "Multilingual intelligent medical assistant",
                "ar": "مساعد طبي ذكي متعدد اللغات"},
    "language": {"fr": "Langue", "en": "Language", "ar": "اللغة"},
    "api_down": {"fr": "L'API ne répond pas. Lancez-la avec : uvicorn app.main:app --port 8000",
                 "en": "The API is not responding. Start it with: uvicorn app.main:app --port 8000",
                 "ar": "واجهة البرمجة لا تستجيب. شغّلها بالأمر: uvicorn app.main:app --port 8000"},
    "disclaimer_title": {"fr": "Important", "en": "Important", "ar": "تنبيه مهم"},
    # chatbot
    "chat_title": {"fr": "Chatbot médical", "en": "Medical chatbot", "ar": "المحادثة الطبية"},
    "chat_intro": {"fr": "Posez une question médicale générale. Les réponses s'appuient sur une base de fiches vérifiées et citent leurs sources.",
                   "en": "Ask a general medical question. Answers rely on a knowledge base and cite their sources.",
                   "ar": "اطرح سؤالًا طبيًا عامًا. تعتمد الإجابات على قاعدة معرفة وتذكر مصادرها."},
    "chat_placeholder": {"fr": "Votre question...", "en": "Your question...", "ar": "سؤالك..."},
    "sources": {"fr": "Sources", "en": "Sources", "ar": "المصادر"},
    "examples": {"fr": "Exemples", "en": "Examples", "ar": "أمثلة"},
    "clear": {"fr": "Effacer la conversation", "en": "Clear conversation", "ar": "مسح المحادثة"},
    "mode_llm": {"fr": "réponse générée par le LLM", "en": "LLM-generated answer", "ar": "إجابة من النموذج اللغوي"},
    "mode_extractive": {"fr": "passages extraits (sans LLM)", "en": "retrieved passages (no LLM)", "ar": "مقاطع مستخرجة (بدون نموذج لغوي)"},
    # symptômes
    "sym_title": {"fr": "Analyse de symptômes", "en": "Symptom checker", "ar": "تحليل الأعراض"},
    "sym_intro": {"fr": "Choisissez vos symptômes ou décrivez-les avec vos mots. Le modèle propose les maladies possibles et explique pourquoi.",
                  "en": "Select your symptoms or describe them in your own words. The model suggests possible conditions and explains why.",
                  "ar": "اختر أعراضك أو صفها بكلماتك. يقترح النموذج الأمراض المحتملة ويشرح السبب."},
    "sym_select": {"fr": "Symptômes", "en": "Symptoms", "ar": "الأعراض"},
    "sym_text": {"fr": "Ou décrivez ce que vous ressentez", "en": "Or describe how you feel", "ar": "أو صف ما تشعر به"},
    "sym_extract": {"fr": "Repérer les symptômes dans le texte", "en": "Detect symptoms in text", "ar": "استخراج الأعراض من النص"},
    "sym_found": {"fr": "Symptômes repérés", "en": "Detected symptoms", "ar": "الأعراض المكتشفة"},
    "sym_none": {"fr": "Aucun symptôme reconnu dans ce texte.", "en": "No symptom recognised in this text.", "ar": "لم يتم التعرف على أي عرض في هذا النص."},
    "analyze": {"fr": "Analyser", "en": "Analyse", "ar": "تحليل"},
    "results": {"fr": "Maladies possibles", "en": "Possible conditions", "ar": "الأمراض المحتملة"},
    "why": {"fr": "Pourquoi ce résultat ?", "en": "Why this result?", "ar": "لماذا هذه النتيجة؟"},
    "why_help": {"fr": "Valeurs SHAP : une barre vers la droite rapproche de la maladie, vers la gauche l'en éloigne. Un symptôme absent peut aussi compter.",
                 "en": "SHAP values: a bar to the right pushes towards the condition, to the left away from it. An absent symptom can also matter.",
                 "ar": "قيم SHAP: العمود نحو اليمين يقرّب من المرض، ونحو اليسار يبعد عنه. قد يؤثر غياب عرض أيضًا."},
    "present": {"fr": "présent", "en": "present", "ar": "موجود"},
    "absent": {"fr": "absent", "en": "absent", "ar": "غائب"},
    "advice": {"fr": "Conseils", "en": "Advice", "ar": "نصائح"},
    "specialist": {"fr": "Spécialiste conseillé", "en": "Suggested specialist", "ar": "الاختصاص المقترح"},
    "urgency": {"fr": "Niveau d'urgence", "en": "Urgency level", "ar": "مستوى الاستعجال"},
    "pdf": {"fr": "Télécharger le rapport PDF", "en": "Download PDF report", "ar": "تحميل التقرير PDF"},
    "top_k": {"fr": "Nombre de résultats", "en": "Number of results", "ar": "عدد النتائج"},
    # dashboard
    "dash_title": {"fr": "Dashboard analytique", "en": "Analytics dashboard", "ar": "لوحة التحليلات"},
    "tab_data": {"fr": "Données", "en": "Data", "ar": "البيانات"},
    "tab_model": {"fr": "Modèle", "en": "Model", "ar": "النموذج"},
    "tab_usage": {"fr": "Utilisation", "en": "Usage", "ar": "الاستخدام"},
    "patients": {"fr": "Patients", "en": "Patients", "ar": "المرضى"},
    "diseases": {"fr": "Maladies", "en": "Conditions", "ar": "الأمراض"},
    "symptoms": {"fr": "Symptômes", "en": "Symptoms", "ar": "الأعراض"},
    "events": {"fr": "Requêtes", "en": "Requests", "ar": "الطلبات"},
    "pdf_dash": {"fr": "Exporter le dashboard en PDF", "en": "Export dashboard as PDF", "ar": "تصدير اللوحة PDF"},
    # annotation
    "ann_title": {"fr": "Annotation médicale", "en": "Medical annotation", "ar": "التوسيم الطبي"},
}


def t(key: str) -> str:
    return TXT[key].get(lang(), TXT[key]["en"])


def lang() -> str:
    return st.session_state.get("lang", "fr")


def setup_page(title_key: str, icon: str = "🩺"):
    st.set_page_config(page_title=f"MedAssist-AI — {TXT[title_key]['fr']}", page_icon=icon, layout="wide")
    with st.sidebar:
        st.markdown(f"### 🩺 MedAssist-AI\n{t('tagline')}")
        current = lang()
        choice = st.selectbox(t("language"), list(LANG_NAMES), index=list(LANG_NAMES).index(current),
                              format_func=LANG_NAMES.get, key="lang_select")
        if choice != current:
            st.session_state["lang"] = choice
            st.rerun()
        health = api_get("/health", quiet=True)
        if health:
            st.caption(f"API ✓ · LLM : {health['llm']['provider']} · "
                       f"{health['retrieval']} · "
                       f"data : {health['dataset']}")
    css = """
    <style>
      h1, h2, h3 {color: #1F2B47;}
      .ma-card {background: #FFFFFF; border: 1px solid #E4DCCD; border-radius: 10px; padding: 14px 18px; margin-bottom: 10px;}
      .ma-ent {padding: 1px 5px; border-radius: 4px; color: white; font-weight: 500;}
    """
    if lang() == "ar":
        css += """
      section.main .block-container, [data-testid="stMainBlockContainer"] {direction: rtl; text-align: right;}
      [data-testid="stMarkdownContainer"] ul {padding-right: 1.2em;}
        """
    st.markdown(css + "</style>", unsafe_allow_html=True)
    st.title(t(title_key))


def _headers():
    return {"X-API-Key": API_KEY} if API_KEY else {}


def api_get(path: str, quiet: bool = False, **params):
    try:
        r = requests.get(f"{API_URL}{path}", params=params, headers=_headers(), timeout=90)
        r.raise_for_status()
        return r.json() if "json" in r.headers.get("content-type", "") else r.content
    except requests.RequestException as exc:
        if not quiet:
            st.error(f"{t('api_down')}\n\n({exc})")
        return None


def api_post(path: str, payload=None, files=None, raw: bool = False):
    try:
        r = requests.post(f"{API_URL}{path}", json=payload, files=files, headers=_headers(), timeout=120)
        if r.status_code == 422:
            st.warning(r.json().get("detail"))
            return None
        r.raise_for_status()
        return r.content if raw else r.json()
    except requests.RequestException as exc:
        st.error(f"{t('api_down')}\n\n({exc})")
        return None


def disclaimer_box(text: str):
    st.info(f"**{t('disclaimer_title')}** — {text}", icon="ℹ️")
