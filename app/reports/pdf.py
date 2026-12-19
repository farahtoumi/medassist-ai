"""Export PDF (fpdf2) : rapport d'analyse de symptômes et rapport du dashboard, en FR/EN/AR.

L'arabe s'écrit de droite à gauche et ses lettres changent de forme selon leur position :
fpdf2 gère cela grâce au moteur de mise en forme HarfBuzz (paquet uharfbuzz) et à la police
DejaVu Sans incluse dans le projet (elle contient les caractères arabes).
"""
import io
from datetime import datetime
from pathlib import Path

from fpdf import FPDF

from ..i18n import DISCLAIMER

FONTS = Path(__file__).parent / "fonts"

T = {
    "title_pred": {"fr": "Rapport d'analyse de symptômes", "en": "Symptom analysis report", "ar": "تقرير تحليل الأعراض"},
    "title_dash": {"fr": "Rapport statistique MedAssist-AI", "en": "MedAssist-AI statistics report", "ar": "التقرير الإحصائي MedAssist-AI"},
    "generated": {"fr": "Généré le", "en": "Generated on", "ar": "تاريخ الإنشاء"},
    "symptoms": {"fr": "Symptômes déclarés", "en": "Reported symptoms", "ar": "الأعراض المصرح بها"},
    "results": {"fr": "Maladies possibles", "en": "Possible conditions", "ar": "الأمراض المحتملة"},
    "proba": {"fr": "Probabilité", "en": "Probability", "ar": "الاحتمال"},
    "urgency": {"fr": "Urgence", "en": "Urgency", "ar": "الاستعجال"},
    "why": {"fr": "Pourquoi ce résultat ? (SHAP)", "en": "Why this result? (SHAP)", "ar": "لماذا هذه النتيجة؟ (SHAP)"},
    "present": {"fr": "présent", "en": "present", "ar": "موجود"},
    "absent": {"fr": "absent", "en": "absent", "ar": "غائب"},
    "advice": {"fr": "Conseils", "en": "Advice", "ar": "نصائح"},
    "specialist": {"fr": "Spécialiste conseillé", "en": "Suggested specialist", "ar": "الاختصاص المقترح"},
    "disease": {"fr": "Maladie", "en": "Condition", "ar": "المرض"},
    "symptom": {"fr": "Symptôme", "en": "Symptom", "ar": "العرض"},
    "status": {"fr": "Statut", "en": "Status", "ar": "الحالة"},
    "alerts": {"fr": "Alertes", "en": "Alerts", "ar": "تنبيهات"},
    "dataset": {"fr": "Jeu de données", "en": "Dataset", "ar": "مجموعة البيانات"},
    "model": {"fr": "Performance du modèle", "en": "Model performance", "ar": "أداء النموذج"},
    "usage": {"fr": "Utilisation de l'application", "en": "Application usage", "ar": "استخدام التطبيق"},
}


# titres des graphiques (en anglais pour l'arabe, voir dashboard_report)
CHART = {
    "patients": {"fr": "Nombre de patients par maladie", "en": "Patients per condition"},
    "freq": {"fr": "Fréquence des symptômes (%)", "en": "Symptom frequency (%)"},
    "shap": {"fr": "Importance moyenne |SHAP| des symptômes", "en": "Mean |SHAP| importance"},
}


class Report(FPDF):
    def __init__(self, lang: str):
        super().__init__(format="A4")
        self.lang = lang
        self.add_font("DejaVu", "", str(FONTS / "DejaVuSans.ttf"))
        self.add_font("DejaVu", "B", str(FONTS / "DejaVuSans-Bold.ttf"))
        try:
            self.set_text_shaping(True)        # nécessaire pour l'arabe (uharfbuzz)
        except Exception:
            pass
        self.set_auto_page_break(True, margin=18)
        self.set_margins(18, 18, 18)
        self.add_page()
        self.align = "R" if lang == "ar" else "L"

    def footer(self):
        self.set_y(-14)
        self.set_font("DejaVu", "", 7)
        self.set_text_color(120)
        self.cell(0, 6, f"MedAssist-AI  —  {self.page_no()}", align="C")

    def h1(self, text):
        self.set_font("DejaVu", "B", 17)
        self.set_text_color(31, 43, 71)
        self.multi_cell(0, 9, text, align=self.align, new_x="LMARGIN", new_y="NEXT")
        self.set_font("DejaVu", "", 8)
        self.set_text_color(110)
        self.multi_cell(0, 5, f"{T['generated'][self.lang]} {datetime.now():%d/%m/%Y %H:%M}", align=self.align, new_x="LMARGIN", new_y="NEXT")
        self.ln(3)

    def h2(self, text):
        self.ln(2)
        self.set_font("DejaVu", "B", 12.5)
        self.set_text_color(63, 97, 152)
        self.multi_cell(0, 7, text, align=self.align, new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0)

    def p(self, text, size=10, bold=False, color=0):
        self.set_font("DejaVu", "B" if bold else "", size)
        self.set_text_color(*((color,) * 3 if isinstance(color, int) else color))
        self.multi_cell(0, 5.6, text, align=self.align, new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0)

    def bullets(self, items):
        for it in items:
            self.p(f"•  {it}")

    def table(self, header, rows, widths):
        if self.lang == "ar":                     # colonnes de droite à gauche
            header, rows, widths = header[::-1], [r[::-1] for r in rows], widths[::-1]
        self.set_font("DejaVu", "B", 9)
        self.set_fill_color(242, 236, 226)
        for h, w in zip(header, widths):
            self.cell(w, 7, str(h), border=1, fill=True, align="C")
        self.ln()
        self.set_font("DejaVu", "", 9)
        for r in rows:
            for v, w in zip(r, widths):
                self.cell(w, 6.5, str(v), border=1, align="C")
            self.ln()
        self.ln(2)

    def image_bytes(self, png: bytes, w=170):
        self.image(io.BytesIO(png), w=w, x=(self.w - w) / 2)
        self.ln(2)

    def disclaimer(self):
        self.ln(4)
        self.p(DISCLAIMER[self.lang], size=8.5, color=110)


def prediction_report(result: dict, lang: str = "fr") -> bytes:
    pdf = Report(lang)
    pdf.h1(T["title_pred"][lang])
    if result.get("alerts"):
        pdf.h2(T["alerts"][lang])
        for a in dict.fromkeys(result["alerts"]):
            pdf.p(a, bold=True, color=(180, 40, 40))
    pdf.h2(T["symptoms"][lang])
    pdf.p(", ".join(s["label"] for s in result.get("known_symptoms", [])) or "—")

    preds = result.get("predictions", [])
    if preds:
        pdf.h2(T["results"][lang])
        rows = [[p["label"], f"{100 * p['probability']:.1f} %", p.get("icd10") or "—", p["urgency_label"]]
                for p in preds]
        pdf.table([T["disease"][lang], T["proba"][lang], "CIM-10" if lang == "fr" else "ICD-10", T["urgency"][lang]], rows,
                  [70, 34, 30, 40])
        if result.get("message"):
            pdf.p(result["message"], size=9, color=(150, 90, 30))

        contrib = result.get("explanation", {}).get("contributions", [])
        if contrib:
            pdf.h2(f"{T['why'][lang]} — {preds[0]['label']}")
            rows = [[c["label"], T["present"][lang] if c["present"] else T["absent"][lang], f"{c['shap_value']:+.3f}"]
                    for c in contrib]
            pdf.table([T["symptom"][lang], T["status"][lang], "SHAP"], rows, [80, 40, 40])

        top = preds[0]
        pdf.h2(f"{T['advice'][lang]} — {top['label']}")
        if top.get("description"):
            pdf.p(top["description"])
        pdf.bullets(top.get("precautions", []))
        if top.get("specialist"):
            pdf.p(f"{T['specialist'][lang]} : {top['specialist']}", bold=True)
    elif result.get("message"):
        pdf.p(result["message"])
    pdf.disclaimer()
    return bytes(pdf.output())


def _bar_png(labels, values, title, color="#3F6198", horizontal=True) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 0.28 * len(labels) + 1.2))
    if horizontal:
        ax.barh(labels[::-1], values[::-1], color=color)
    else:
        ax.bar(labels, values, color=color)
    ax.set_title(title, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140)
    plt.close(fig)
    return buf.getvalue()


def dashboard_report(dataset: dict, model: dict, usage: dict, lang: str = "fr") -> bytes:
    # Les graphiques matplotlib ne savent pas mettre en forme l'arabe : on y garde les libellés anglais.
    chart_lang_note = lang == "ar"
    cl = "en" if lang == "ar" else lang
    pdf = Report(lang)
    pdf.h1(T["title_dash"][lang])

    pdf.h2(T["dataset"][lang])
    lines = {
        "fr": f"Source : {dataset['source']} — {dataset['n_patients']} patients, {dataset['n_diseases']} maladies, "
              f"{dataset['n_symptoms']} symptômes, {dataset['mean_symptoms_per_patient']} symptômes par patient en moyenne.",
        "en": f"Source: {dataset['source']} — {dataset['n_patients']} patients, {dataset['n_diseases']} conditions, "
              f"{dataset['n_symptoms']} symptoms, {dataset['mean_symptoms_per_patient']} symptoms per patient on average.",
        "ar": f"المصدر: {dataset['source']} — {dataset['n_patients']} مريض، {dataset['n_diseases']} مرض، "
              f"{dataset['n_symptoms']} عرض، بمعدل {dataset['mean_symptoms_per_patient']} أعراض لكل مريض.",
    }
    pdf.p(lines[lang])
    dc = dataset["disease_counts"]
    key = "disease" if chart_lang_note else "label"
    pdf.image_bytes(_bar_png([d[key] for d in dc], [d["count"] for d in dc], CHART["patients"][cl]), w=125)
    sf = dataset["symptom_frequency"][:15]
    key = "symptom" if chart_lang_note else "label"
    pdf.image_bytes(_bar_png([s[key] for s in sf], [100 * s["frequency"] for s in sf], CHART["freq"][cl],
                             color="#5E8C6A"), w=125)

    pdf.add_page()
    pdf.h2(T["model"][lang])
    t = model["test"]
    pdf.table(["Model", "Accuracy", "F1 macro", "Top-3"],
              [[model["best_model"], f"{t['accuracy']:.3f}", f"{t['f1_macro']:.3f}", f"{t['top3_accuracy']:.3f}"]],
              [60, 35, 35, 35])
    pdf.table(["Model (CV)", "F1 macro", "±"],
              [[n, f"{v['f1_macro_mean']:.3f}", f"{v['f1_macro_std']:.3f}"] for n, v in model["comparison"].items()],
              [70, 45, 45])
    rb = model.get("robustness_by_model") or {}
    if rb:
        pdf.table(["Robustness", "1/2 symptoms", "1/2 + noise"],
                  [[n, f"{r['partial']['accuracy']:.3f}", f"{r['partial_noise']['accuracy']:.3f}"] for n, r in rb.items()],
                  [60, 50, 50])
    imp = model["shap_global_importance"]
    key = "symptom" if chart_lang_note else "label"
    pdf.image_bytes(_bar_png([d[key] for d in imp], [d["importance"] for d in imp], CHART["shap"][cl], color="#D9824A"),
                    w=150)

    pdf.h2(T["usage"][lang])
    if usage.get("n_events"):
        rows = [[k, v] for k, v in usage["by_module"].items()]
        pdf.table(["Module", "N"], rows, [80, 40])
        extra = {"fr": f"Alertes d'urgence déclenchées : {usage['emergency_alerts']} — temps de réponse moyen : {usage['avg_latency_ms']} ms",
                 "en": f"Emergency alerts: {usage['emergency_alerts']} — average response time: {usage['avg_latency_ms']} ms",
                 "ar": f"تنبيهات الطوارئ: {usage['emergency_alerts']} — متوسط زمن الاستجابة: {usage['avg_latency_ms']} ms"}
        pdf.p(extra[lang])
    else:
        pdf.p("—")
    pdf.disclaimer()
    return bytes(pdf.output())
