import plotly.graph_objects as go
import streamlit as st

from common import COLORS, api_get, api_post, disclaimer_box, lang, setup_page, t

setup_page("sym_title", "🩺")
L = lang()
st.caption(t("sym_intro"))

cat = api_get("/catalog", lang=L)
if not cat:
    st.stop()
labels = {s["key"]: s["label"] for s in cat["symptoms"]}
st.session_state.setdefault("sym_sel", [])
st.session_state.sym_sel = [s for s in st.session_state.sym_sel if s in labels]   # si la langue/les données changent


def extract():
    """Callback : appelle l'API sur le texte libre et ajoute les symptômes trouvés à la sélection."""
    text = st.session_state.get("sym_text", "").strip()
    if not text:
        return
    res = api_post("/symptoms/extract", {"text": text})
    if res is not None:
        found = [s["key"] for s in res["symptoms"]]
        st.session_state.sym_found = found
        st.session_state.sym_sel = list(dict.fromkeys(st.session_state.sym_sel + found))


left, right = st.columns([1, 1.25], gap="large")
with left:
    st.text_area(t("sym_text"), key="sym_text", height=90,
                 placeholder={"fr": "Ex. : j'ai de la fièvre élevée, mal à la tête et des frissons depuis hier",
                              "en": "e.g. I have a high fever, headache and chills since yesterday",
                              "ar": "مثال: عندي حمى شديدة وصداع وقشعريرة منذ أمس"}[L])
    st.button(t("sym_extract"), on_click=extract)
    if "sym_found" in st.session_state:
        found = st.session_state.pop("sym_found")
        st.caption(f"{t('sym_found')} : " + (", ".join(labels[s] for s in found) if found else t("sym_none")))
    st.multiselect(t("sym_select"), options=list(labels), format_func=labels.get, key="sym_sel")
    top_k = st.slider(t("top_k"), 1, 5, 3)
    go_btn = st.button(t("analyze"), type="primary", width="stretch", disabled=not st.session_state.sym_sel)

payload = {"symptoms": st.session_state.sym_sel, "lang": L, "top_k": top_k}
if go_btn:
    st.session_state.sym_result = api_post("/symptoms/predict", payload)
    st.session_state.sym_payload = payload

res = st.session_state.get("sym_result")
with right:
    if res:
        for a in res.get("alerts", []):
            st.error(a, icon="🚨")
        if res.get("message"):
            st.warning(res["message"])
        preds = res["predictions"]
        if preds:
            st.subheader(t("results"))
            fig = go.Figure(go.Bar(
                x=[100 * p["probability"] for p in preds][::-1], y=[p["label"] for p in preds][::-1], orientation="h",
                marker_color=[COLORS["red"] if p["urgency"] == "high" else COLORS["blue"] for p in preds][::-1],
                text=[f"{100 * p['probability']:.1f} %" for p in preds][::-1], textposition="auto"))
            fig.update_layout(height=60 + 45 * len(preds), margin=dict(l=10, r=10, t=10, b=10),
                              xaxis=dict(range=[0, 100], title="%"), plot_bgcolor="rgba(0,0,0,0)",
                              paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch")

            contrib = res["explanation"]["contributions"]
            if contrib:
                st.subheader(f"{t('why')} — {preds[0]['label']}")
                st.caption(t("why_help"))
                c = sorted(contrib, key=lambda d: d["shap_value"])
                fig = go.Figure(go.Bar(
                    x=[d["shap_value"] for d in c],
                    y=[f"{d['label']} ({t('present') if d['present'] else t('absent')})" for d in c], orientation="h",
                    marker_color=[COLORS["green"] if d["shap_value"] > 0 else COLORS["orange"] for d in c]))
                fig.update_layout(height=60 + 32 * len(c), margin=dict(l=10, r=10, t=10, b=10),
                                  xaxis_title="SHAP", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, width="stretch")

if res and res.get("predictions"):
    st.divider()
    cols = st.columns(len(res["predictions"]))
    for col, p in zip(cols, res["predictions"]):
        with col, st.container(border=True):
            badge = {"high": "🔴", "medium": "🟠", "low": "🟢"}[p["urgency"]]
            st.markdown(f"#### {p['label']}")
            st.caption(f"{'CIM-10' if L == 'fr' else 'ICD-10'} {p['icd10'] or '—'} · {t('urgency')} : {badge} {p['urgency_label']}")
            st.write(p["description"])
            st.markdown(f"**{t('advice')}**\n" + "\n".join(f"- {x}" for x in p["precautions"]))
            st.markdown(f"**{t('specialist')}** : {p['specialist']}")
    pdf = api_post("/reports/prediction.pdf", st.session_state.sym_payload, raw=True)
    if pdf:
        st.download_button(t("pdf"), pdf, file_name="medassist_analyse.pdf", mime="application/pdf")
    disclaimer_box(res["disclaimer"])
elif not res:
    disclaimer_box(cat["disclaimer"])
