"""Page d'accueil. Lancement : streamlit run ui/Accueil.py"""
import streamlit as st

from common import api_get, disclaimer_box, lang, setup_page

setup_page("app_title")
L = lang()

INTRO = {
    "fr": "Plateforme d'aide à l'information médicale en **français, anglais et arabe** : un chatbot qui cite ses "
          "sources, une analyse de symptômes qui explique ses résultats, un outil d'annotation pour construire des "
          "données médicales multilingues et un tableau de bord statistique.",
    "en": "A medical information platform in **French, English and Arabic**: a chatbot that cites its sources, an "
          "explainable symptom checker, an annotation tool to build multilingual medical data, and an analytics dashboard.",
    "ar": "منصة للمعلومات الطبية **بالعربية والفرنسية والإنجليزية**: محادثة تذكر مصادرها، وتحليل أعراض يشرح نتائجه، "
          "وأداة توسيم لبناء بيانات طبية متعددة اللغات، ولوحة إحصائيات.",
}
MODULES = [
    ("pages/1_Chatbot.py", "💬", {"fr": "Chatbot médical (RAG)", "en": "Medical chatbot (RAG)", "ar": "المحادثة الطبية (RAG)"},
     {"fr": "Qdrant + LangChain : retrouve les fiches pertinentes puis répond en citant [1], [2]...",
      "en": "Qdrant + LangChain: retrieves relevant sheets, then answers citing [1], [2]...",
      "ar": "Qdrant + LangChain: يسترجع الوثائق المناسبة ثم يجيب مع ذكر [1]، [2]..."}),
    ("pages/2_Symptomes.py", "🩺", {"fr": "Analyse de symptômes", "en": "Symptom checker", "ar": "تحليل الأعراض"},
     {"fr": "Classification probabiliste + explications SHAP + alertes d'urgence.",
      "en": "Probabilistic classification + SHAP explanations + emergency alerts.",
      "ar": "تصنيف احتمالي + تفسيرات SHAP + تنبيهات الطوارئ."}),
    ("pages/3_Annotation.py", "🏷️", {"fr": "Annotation médicale", "en": "Medical annotation", "ar": "التوسيم الطبي"},
     {"fr": "Pré-annotation, export Doccano / Label Studio, conversion BIO, accord inter-annotateurs.",
      "en": "Pre-annotation, Doccano / Label Studio export, BIO conversion, inter-annotator agreement.",
      "ar": "توسيم أولي، تصدير Doccano / Label Studio، تحويل BIO، الاتفاق بين الموسِّمين."}),
    ("pages/4_Dashboard.py", "📊", {"fr": "Dashboard analytique", "en": "Analytics dashboard", "ar": "لوحة التحليلات"},
     {"fr": "Graphiques interactifs Plotly, performance du modèle, export PDF.",
      "en": "Interactive Plotly charts, model performance, PDF export.",
      "ar": "رسوم Plotly تفاعلية، أداء النموذج، تصدير PDF."}),
]

st.markdown(INTRO[L])
cols = st.columns(2)
for i, (page, icon, name, desc) in enumerate(MODULES):
    with cols[i % 2]:
        with st.container(border=True):
            st.page_link(page, label=f"**{name[L]}**", icon=icon)
            st.caption(desc[L])

st.subheader({"fr": "Architecture", "en": "Architecture", "ar": "البنية"}[L])
st.code("Streamlit  →  API FastAPI  →  Modules IA (RAG · Symptômes · Annotation · Stats)\n"
        "                                 ↓                ↓\n"
        "                      Qdrant (vecteurs)    LLM (OpenAI / Groq / Ollama / aucun)", language=None)

cat = api_get("/catalog", lang=L)
if cat:
    disclaimer_box(cat["disclaimer"])
