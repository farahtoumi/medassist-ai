import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import COLORS, api_get, lang, setup_page, t

setup_page("dash_title", "📊")
L = lang()
ds = api_get("/analytics/dataset", lang=L)
mo = api_get("/analytics/model", lang=L)
us = api_get("/analytics/usage", lang=L) or {}
if not ds or not mo:
    st.stop()

PALETTE = [COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["navy"], "#8FA9CF", "#E2B48F", "#9BB8A2",
           "#6C7A99", "#C58B6B", "#4E7A5B"]
X = {
    "by_disease": {"fr": "Patients par maladie", "en": "Patients per condition", "ar": "المرضى حسب المرض"},
    "sym_freq": {"fr": "Symptômes les plus fréquents (% des patients)", "en": "Most frequent symptoms (% of patients)", "ar": "الأعراض الأكثر شيوعًا (% من المرضى)"},
    "cooc": {"fr": "Co-occurrence des symptômes (part des patients ayant les deux)", "en": "Symptom co-occurrence (share of patients with both)", "ar": "تزامن الأعراض"},
    "age": {"fr": "Âge par maladie", "en": "Age by condition", "ar": "العمر حسب المرض"},
    "month": {"fr": "Cas par mois (saisonnalité)", "en": "Cases per month (seasonality)", "ar": "الحالات حسب الشهر"},
    "sex": {"fr": "Sexe", "en": "Sex", "ar": "الجنس"},
    "region": {"fr": "Région", "en": "Region", "ar": "المنطقة"},
    "compare": {"fr": "Comparaison des modèles (F1 macro, validation croisée)", "en": "Model comparison (macro F1, cross-validation)", "ar": "مقارنة النماذج"},
    "robust": {"fr": "Test de robustesse : accuracy quand le patient ne cite qu'environ la moitié de ses symptômes",
               "en": "Robustness test: accuracy when the patient reports only about half of their symptoms",
               "ar": "اختبار المتانة: الدقة عندما يذكر المريض نصف أعراضه تقريبًا"},
    "robust_help": {"fr": "Un score parfait sur le test complet peut cacher un problème trop facile. Ce test retire environ la moitié des symptômes de chaque patient du test (et, dans le 3e cas, ajoute un symptôme au hasard), pour se rapprocher d'un vrai patient.",
                    "en": "A perfect score on the full test can hide an overly easy problem. This test removes about half of each test patient's symptoms (and, in the third case, adds a random one) to look more like a real patient.",
                    "ar": "قد تخفي النتيجة المثالية مسألة سهلة جدًا. يحذف هذا الاختبار نصف أعراض كل مريض تقريبًا (ويضيف عرضًا عشوائيًا في الحالة الثالثة) ليقترب من مريض حقيقي."},
    "full": {"fr": "test complet", "en": "full test", "ar": "الاختبار الكامل"},
    "half": {"fr": "moitié des symptômes", "en": "half of the symptoms", "ar": "نصف الأعراض"},
    "half_noise": {"fr": "moitié + 1 au hasard", "en": "half + 1 random", "ar": "النصف + عرض عشوائي"},
    "f1_class": {"fr": "F1 par maladie (jeu de test)", "en": "F1 per condition (test set)", "ar": "F1 لكل مرض"},
    "cm": {"fr": "Matrice de confusion", "en": "Confusion matrix", "ar": "مصفوفة الالتباس"},
    "shap": {"fr": "Importance globale des symptômes (moyenne |SHAP|)", "en": "Global symptom importance (mean |SHAP|)", "ar": "الأهمية العامة للأعراض"},
    "no_usage": {"fr": "Pas encore d'utilisation enregistrée. Utilisez le chatbot ou l'analyse de symptômes.",
                 "en": "No usage recorded yet. Try the chatbot or the symptom checker.", "ar": "لا يوجد استخدام مسجل بعد."},
    "privacy": {"fr": "Le journal n'enregistre ni les questions ni les symptômes saisis : seulement le module, la langue et le résultat principal.",
                "en": "The log never stores questions or symptoms, only the module, language and main result.",
                "ar": "لا يحفظ السجل الأسئلة ولا الأعراض، فقط الوحدة واللغة والنتيجة الرئيسية."},
    "synthetic": {"fr": "Données de démonstration synthétiques : âge, saison et région illustrent le dashboard, ce ne sont pas des statistiques réelles.",
                  "en": "Synthetic demo data: age, season and region illustrate the dashboard, they are not real statistics.",
                  "ar": "بيانات تجريبية اصطناعية: العمر والموسم والمنطقة للتوضيح فقط وليست إحصاءات حقيقية."},
}


def x(k):
    return X[k][L]


def style(fig, h=380):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=COLORS["navy"]), legend_title_text="")
    return fig


k = st.columns(6)
k[0].metric(t("patients"), f"{ds['n_patients']:,}".replace(",", " "))
k[1].metric(t("diseases"), ds["n_diseases"])
k[2].metric(t("symptoms"), ds["n_symptoms"])
k[3].metric("Accuracy", f"{100 * mo['test']['accuracy']:.1f} %")
k[4].metric("F1 macro", f"{mo['test']['f1_macro']:.3f}")
k[5].metric(t("events"), us.get("n_events", 0))

tab1, tab2, tab3 = st.tabs([t("tab_data"), t("tab_model"), t("tab_usage")])

with tab1:
    if ds["source"] == "demo":
        st.caption("ℹ️ " + x("synthetic"))
    c1, c2 = st.columns(2)
    dc = pd.DataFrame(ds["disease_counts"]).sort_values("count")
    c1.plotly_chart(style(px.bar(dc, x="count", y="label", orientation="h", title=x("by_disease"),
                                 color_discrete_sequence=[COLORS["blue"]]), 520).update_yaxes(title=None),
                    width="stretch")
    sf = pd.DataFrame(ds["symptom_frequency"]).sort_values("frequency")
    sf["%"] = 100 * sf["frequency"]
    c2.plotly_chart(style(px.bar(sf, x="%", y="label", orientation="h", title=x("sym_freq"),
                                 color_discrete_sequence=[COLORS["green"]]), 520).update_yaxes(title=None),
                    width="stretch")

    co = ds["cooccurrence"]
    fig = go.Figure(go.Heatmap(z=co["matrix"], x=co["labels"], y=co["labels"], colorscale="Blues"))
    st.plotly_chart(style(fig.update_layout(title=x("cooc")), 520), width="stretch")

    if "age_by_disease" in ds:
        ages = pd.DataFrame(ds["age_by_disease"]).explode("age")
        ages["age"] = ages["age"].astype(int)
        st.plotly_chart(style(px.box(ages, x="disease", y="age", title=x("age"),
                                     color_discrete_sequence=[COLORS["orange"]]), 420).update_xaxes(title=None),
                        width="stretch")
    if "monthly" in ds:
        m = pd.DataFrame(ds["monthly"])
        options = sorted(m["label"].unique())
        default = [o for o in options if o in ("Grippe", "Influenza (flu)", "الإنفلونزا", "Paludisme", "Malaria",
                                                "الملاريا", "Rhinite allergique", "Allergic rhinitis",
                                                "التهاب الأنف التحسسي")] or options[:3]
        chosen = st.multiselect(x("month"), options, default=default)
        fig = px.line(m[m["label"].isin(chosen)].sort_values("month"), x="month", y="count", color="label",
                      markers=True, color_discrete_sequence=PALETTE)
        st.plotly_chart(style(fig.update_xaxes(dtick=1), 360), width="stretch")
    c3, c4 = st.columns(2)
    if "sex_counts" in ds:
        c3.plotly_chart(style(px.pie(names=list(ds["sex_counts"]), values=list(ds["sex_counts"].values()),
                                     title=x("sex"), hole=0.5, color_discrete_sequence=PALETTE), 320),
                        width="stretch")
    if "region_counts" in ds:
        c4.plotly_chart(style(px.bar(x=list(ds["region_counts"]), y=list(ds["region_counts"].values()),
                                     title=x("region"), color_discrete_sequence=[COLORS["navy"]]), 320),
                        width="stretch")

with tab2:
    st.markdown(f"**{mo['best_model']}** · train = {mo['n_train']} · test = {mo['n_test']} · "
                f"top-3 accuracy = {100 * mo['test']['top3_accuracy']:.1f} %")
    c1, c2 = st.columns(2)
    comp = pd.DataFrame([{"model": n, "f1": v["f1_macro_mean"], "std": v["f1_macro_std"]} for n, v in mo["comparison"].items()])
    fig = px.bar(comp, x="model", y="f1", error_y="std", title=x("compare"),
                 color=comp["model"].eq(mo["best_model"]).map({True: "✓", False: ""}),
                 color_discrete_map={"✓": COLORS["blue"], "": COLORS["light"]})
    lo = max(0.0, comp["f1"].min() - 3 * comp["std"].max() - 0.02)
    c1.plotly_chart(style(fig.update_yaxes(range=[lo, 1]).update_layout(showlegend=False)), width="stretch")
    rb = mo.get("robustness_by_model") or {}
    if rb:
        rows = []
        for n, r in rb.items():
            if n == mo["best_model"]:
                rows.append({"model": n, "scenario": x("full"), "accuracy": mo["test"]["accuracy"]})
            rows.append({"model": n, "scenario": x("half"), "accuracy": r["partial"]["accuracy"]})
            rows.append({"model": n, "scenario": x("half_noise"), "accuracy": r["partial_noise"]["accuracy"]})
        fig = px.bar(pd.DataFrame(rows), x="model", y="accuracy", color="scenario", barmode="group",
                     title=x("robust"), color_discrete_sequence=[COLORS["blue"], COLORS["green"], COLORS["orange"]])
        st.plotly_chart(style(fig.update_yaxes(range=[0.5, 1.0]), 380), width="stretch")
        st.caption(x("robust_help"))
    pc = pd.DataFrame(mo["per_class"]).sort_values("f1")
    c2.plotly_chart(style(px.bar(pc, x="f1", y="label", orientation="h", title=x("f1_class"),
                                 hover_data=["precision", "recall", "support"],
                                 color_discrete_sequence=[COLORS["green"]]), 460).update_yaxes(title=None),
                    width="stretch")
    cm = mo["confusion_matrix"]
    fig = go.Figure(go.Heatmap(z=cm["matrix"], x=cm["labels"], y=cm["labels"], colorscale="Blues", text=cm["matrix"],
                               texttemplate="%{text}"))
    st.plotly_chart(style(fig.update_layout(title=x("cm"), xaxis_title="↓ prédit / predicted",
                                            yaxis_title="réel / actual"), 560), width="stretch")
    sh = pd.DataFrame(mo["shap_global_importance"]).sort_values("importance")
    st.plotly_chart(style(px.bar(sh, x="importance", y="label", orientation="h", title=x("shap"),
                                 color_discrete_sequence=[COLORS["orange"]]), 460).update_yaxes(title=None),
                    width="stretch")

with tab3:
    st.caption("🔒 " + x("privacy"))
    if not us.get("n_events"):
        st.info(x("no_usage"))
    else:
        c1, c2 = st.columns(2)
        c1.plotly_chart(style(px.pie(names=list(us["by_module"]), values=list(us["by_module"].values()), hole=0.5,
                                     title="Modules", color_discrete_sequence=PALETTE), 320), width="stretch")
        c2.plotly_chart(style(px.pie(names=list(us["by_lang"]), values=list(us["by_lang"].values()), hole=0.5,
                                     title=t("language"), color_discrete_sequence=PALETTE), 320), width="stretch")
        st.plotly_chart(style(px.bar(pd.DataFrame(us["by_day"]), x="day", y="count", title=t("events"),
                                     color_discrete_sequence=[COLORS["blue"]]), 300), width="stretch")
        if us["top_predictions"]:
            st.dataframe(pd.DataFrame(us["top_predictions"])[["label", "count"]], width="stretch", hide_index=True)
        st.caption(f"🚨 {us['emergency_alerts']} · ⏱ {us['avg_latency_ms']} ms")

st.divider()
if st.button(t("pdf_dash")):
    pdf = api_get("/reports/dashboard.pdf", lang=L)
    if pdf:
        st.download_button("⬇ PDF", pdf, file_name="medassist_dashboard.pdf", mime="application/pdf")
