"""Statistiques pour le dashboard (Module 4) : jeu de données, modèle et utilisation de l'application."""
from datetime import datetime

import pandas as pd

from ..catalog import label, load_catalog
from ..config import settings
from ..db import fetch_events
from ..symptoms.model import load_metrics


def dataset_overview(lang: str = "fr", top_n: int = 20) -> dict:
    df = pd.read_csv(settings.dataset_path)
    cat = load_catalog()
    sym_cols = [s for s in cat["symptoms"] if s in df.columns]

    diseases = df["disease"].value_counts()
    freq = df[sym_cols].mean().sort_values(ascending=False)
    top = list(freq.index[:12])
    cooc = (df[top].T @ df[top]) / len(df)          # part des patients ayant les deux symptômes
    n_sym = df[sym_cols].sum(axis=1)

    out = {
        "source": cat.get("source"),
        "n_patients": int(len(df)), "n_diseases": int(diseases.size), "n_symptoms": len(sym_cols),
        "mean_symptoms_per_patient": round(float(n_sym.mean()), 2),
        "disease_counts": [{"disease": d, "label": label("diseases", d, lang), "count": int(c)}
                           for d, c in diseases.items()],
        "symptom_frequency": [{"symptom": s, "label": label("symptoms", s, lang), "frequency": round(float(v), 4)}
                              for s, v in freq.head(top_n).items()],
        "cooccurrence": {"labels": [label("symptoms", s, lang) for s in top],
                         "matrix": cooc.round(4).values.tolist()},
        "urgency_counts": pd.Series([cat["diseases"].get(d, {}).get("urgency", "medium") for d in df["disease"]])
                          .value_counts().to_dict(),
    }
    if "age" in df:
        out["age_by_disease"] = [{"disease": label("diseases", d, lang), "age": a}
                                 for d, a in df.groupby("disease")["age"].apply(list).items()]
        bins = pd.cut(df["age"], [0, 14, 24, 44, 64, 120], labels=["0-14", "15-24", "25-44", "45-64", "65+"])
        out["age_groups"] = {str(k): int(v) for k, v in bins.value_counts().sort_index().items()}
    if "sex" in df:
        out["sex_counts"] = df["sex"].value_counts().to_dict()
    if "month" in df:
        m = df.groupby(["month", "disease"]).size().reset_index(name="count")
        m["label"] = m["disease"].map(lambda d: label("diseases", d, lang))
        out["monthly"] = m.to_dict(orient="records")
    if "region" in df:
        out["region_counts"] = df["region"].value_counts().to_dict()
    return out


def model_overview(lang: str = "fr") -> dict:
    m = load_metrics()
    per_class = [{"disease": d, "label": label("diseases", d, lang), "precision": round(v["precision"], 3),
                  "recall": round(v["recall"], 3), "f1": round(v["f1-score"], 3), "support": int(v["support"])}
                 for d, v in m["per_class"].items() if isinstance(v, dict) and d in load_catalog()["diseases"]]
    return {
        "best_model": m["best_model"], "test": m["test"], "comparison": m["model_comparison_cv"],
        "n_train": m["n_train"], "n_test": m["n_test"], "per_class": per_class,
        "robustness": m.get("robustness", {}), "robustness_by_model": m.get("robustness_by_model", {}),
        "confusion_matrix": {"labels": [label("diseases", d, lang) for d in m["confusion_matrix"]["labels"]],
                             "matrix": m["confusion_matrix"]["matrix"]},
        "shap_global_importance": [{**d, "label": label("symptoms", d["symptom"], lang)}
                                   for d in m["shap_global_importance"][:15]],
    }


def usage_overview(lang: str = "fr") -> dict:
    ev = pd.DataFrame(fetch_events())
    if ev.empty:
        return {"n_events": 0}
    ev["day"] = ev["ts"].map(lambda t: datetime.fromtimestamp(t).strftime("%Y-%m-%d"))
    sym = ev[ev["module"] == "symptoms"]
    return {
        "n_events": int(len(ev)),
        "by_module": ev["module"].value_counts().to_dict(),
        "by_lang": ev["lang"].replace("", "?").value_counts().to_dict(),
        "by_day": ev.groupby("day").size().reset_index(name="count").to_dict(orient="records"),
        "emergency_alerts": int(ev["emergency"].sum()),
        "avg_latency_ms": round(float(ev["latency_ms"].mean()), 1),
        "top_predictions": [{"disease": d, "label": label("diseases", d, lang), "count": int(c)}
                            for d, c in sym["result"].value_counts().head(10).items()],
    }
