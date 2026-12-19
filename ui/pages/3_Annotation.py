import html
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from common import COLORS, api_post, lang, setup_page

setup_page("ann_title", "🏷️")
L = lang()
ROOT = Path(__file__).resolve().parents[2]
ENT_COLORS = {"DISEASE": COLORS["orange"], "SYMPTOM": COLORS["blue"], "DRUG": COLORS["green"]}
X = {
    "intro": {"fr": "Préparer un mini-corpus médical multilingue annoté (maladies, symptômes, médicaments) pour entraîner un modèle NER.",
              "en": "Build a small annotated multilingual medical corpus (diseases, symptoms, drugs) to train an NER model.",
              "ar": "إعداد مدونة طبية صغيرة موسومة ومتعددة اللغات (أمراض، أعراض، أدوية) لتدريب نموذج NER."},
    "tab1": {"fr": "1. Pré-annoter", "en": "1. Pre-annotate", "ar": "1. التوسيم الأولي"},
    "tab2": {"fr": "2. Convertir en BIO", "en": "2. Convert to BIO", "ar": "2. التحويل إلى BIO"},
    "tab3": {"fr": "3. Contrôle qualité", "en": "3. Quality check", "ar": "3. مراقبة الجودة"},
    "tab4": {"fr": "Guide", "en": "Guide", "ar": "الدليل"},
    "texts": {"fr": "Une phrase par ligne", "en": "One sentence per line", "ar": "جملة واحدة في كل سطر"},
    "sample": {"fr": "Charger les 30 phrases d'exemple (FR/EN/AR)", "en": "Load the 30 sample sentences (FR/EN/AR)",
               "ar": "تحميل 30 جملة مثال"},
    "run": {"fr": "Pré-annoter", "en": "Pre-annotate", "ar": "توسيم أولي"},
    "upload": {"fr": "Export Doccano (.jsonl) ou Label Studio (.json)", "en": "Doccano (.jsonl) or Label Studio (.json) export",
               "ar": "ملف تصدير Doccano (.jsonl) أو Label Studio (.json)"},
    "ann_a": {"fr": "Annotateur A (ou pré-annotation)", "en": "Annotator A (or pre-annotation)", "ar": "الموسِّم أ (أو التوسيم الأولي)"},
    "ann_b": {"fr": "Annotateur B (référence)", "en": "Annotator B (reference)", "ar": "الموسِّم ب (المرجع)"},
    "kappa_help": {"fr": "Kappa de Cohen : accord corrigé du hasard. > 0,8 très bon, 0,6–0,8 bon, < 0,6 à revoir (règles d'annotation à clarifier).",
                   "en": "Cohen's kappa: chance-corrected agreement. > 0.8 very good, 0.6–0.8 good, < 0.6 revise the guidelines.",
                   "ar": "معامل كابا لكوهين: الاتفاق بعد استبعاد الصدفة. > 0.8 ممتاز، 0.6–0.8 جيد، < 0.6 يجب مراجعة القواعد."},
}


def x(k):
    return X[k][L]


def highlight(rec: dict) -> str:
    text, out, pos = rec["text"], [], 0
    for s, e, lab in sorted(rec["label"]):
        out.append(html.escape(text[pos:s]))
        out.append(f'<span class="ma-ent" style="background:{ENT_COLORS.get(lab, "#888")}" title="{lab}">'
                   f'{html.escape(text[s:e])} <small>{lab}</small></span>')
        pos = e
    out.append(html.escape(text[pos:]))
    return f'<div dir="auto" style="margin:6px 0; line-height:2">{"".join(out)}</div>'


st.caption(x("intro"))
tab1, tab2, tab3, tab4 = st.tabs([x("tab1"), x("tab2"), x("tab3"), x("tab4")])

with tab1:
    if st.button(x("sample")):
        lines = [json.loads(line)["text"] for line in (ROOT / "data/annotation/raw_texts.jsonl").read_text(encoding="utf-8").splitlines() if line]
        st.session_state.ann_text = "\n".join(lines)
    st.text_area(x("texts"), key="ann_text", height=180)
    if st.button(x("run"), type="primary"):
        texts = [s for s in st.session_state.ann_text.splitlines() if s.strip()]
        if texts:
            st.session_state.ann_res = api_post("/annotation/preannotate", {"texts": texts})
    res = st.session_state.get("ann_res")
    if res:
        s = res["stats"]
        c = st.columns(4)
        c[0].metric("Textes / Texts", s["n_texts"])
        for col, lab in zip(c[1:], ["DISEASE", "SYMPTOM", "DRUG"]):
            col.metric(lab, s["by_label"].get(lab, 0))
        st.markdown("".join(highlight(r) for r in res["records"]), unsafe_allow_html=True)
        d1, d2 = st.columns(2)
        d1.download_button("⬇ Doccano (.jsonl)", "\n".join(json.dumps(r, ensure_ascii=False) for r in res["records"]),
                           file_name="preannotated_doccano.jsonl")
        d2.download_button("⬇ Label Studio (.json)", json.dumps(res["label_studio"], ensure_ascii=False, indent=1),
                           file_name="preannotated_labelstudio.json")
        if s["by_lang_label"]:
            fig = px.bar(pd.DataFrame(s["by_lang_label"]), x="lang", y="count", color="label", barmode="group",
                         color_discrete_map=ENT_COLORS)
            fig.update_layout(height=300, margin=dict(t=10, b=10), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch")

with tab2:
    up = st.file_uploader(x("upload"), type=["jsonl", "json"], key="bio_up")
    if up:
        imp = api_post("/annotation/import", files={"file": (up.name, up.getvalue())})
        if imp:
            bio = api_post("/annotation/bio", imp["records"])
            if bio:
                first = bio["records"][0]
                st.dataframe(pd.DataFrame({"token": first["tokens"], "tag": first["ner_tags"]}).T, width="stretch")
                st.download_button("⬇ BIO (.conll)", bio["conll"], file_name="corpus.bio.conll")
                st.download_button("⬇ BIO (.jsonl)", "\n".join(json.dumps(r, ensure_ascii=False) for r in bio["records"]),
                                   file_name="corpus.bio.jsonl")
                st.code(bio["conll"][:1200], language=None)

with tab3:
    c1, c2 = st.columns(2)
    fa = c1.file_uploader(x("ann_a"), type=["jsonl", "json"], key="ag_a")
    fb = c2.file_uploader(x("ann_b"), type=["jsonl", "json"], key="ag_b")
    if fa and fb:
        ra = api_post("/annotation/import", files={"file": (fa.name, fa.getvalue())})
        rb = api_post("/annotation/import", files={"file": (fb.name, fb.getvalue())})
        if ra and rb:
            ag = api_post("/annotation/agreement", {"annotator_a": ra["records"], "annotator_b": rb["records"]})
            if ag:
                m = st.columns(4)
                m[0].metric("Kappa", f"{ag['token_kappa']:.3f}")
                m[1].metric("Précision / Precision", f"{ag['entity']['precision']:.3f}")
                m[2].metric("Rappel / Recall", f"{ag['entity']['recall']:.3f}")
                m[3].metric("F1", f"{ag['entity']['f1']:.3f}")
                st.caption(x("kappa_help"))
                st.dataframe(pd.DataFrame(ag["per_label"]).T, width="stretch")

with tab4:
    st.markdown((ROOT / "data/annotation/GUIDE_ANNOTATION.md").read_text(encoding="utf-8"))
