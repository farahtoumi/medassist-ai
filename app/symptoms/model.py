"""
Analyse de symptômes (Module 2) : entraînement, prédiction probabiliste et explications SHAP.

Représentation : un patient = un vecteur binaire (1 si le symptôme est présent, 0 sinon).
On compare trois classifieurs classiques et on garde celui qui a le meilleur F1 macro en
validation croisée :
  - Régression logistique : linéaire, rapide, probabilités bien calibrées, facile à expliquer ;
  - Random Forest : non linéaire, capte des combinaisons de symptômes ;
  - Naive Bayes de Bernoulli : modèle de référence (baseline) pensé pour des données binaires.
Le F1 macro donne le même poids à chaque maladie : une maladie rare compte autant qu'une fréquente.
"""
import json
import logging
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             top_k_accuracy_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import BernoulliNB

from ..catalog import check_red_flags, label, load_catalog
from ..config import settings
from ..i18n import DISCLAIMER, LOW_CONFIDENCE, URGENCY_LABEL

log = logging.getLogger(__name__)
MODEL_PATH = settings.models_dir / "symptom_model.joblib"
METRICS_PATH = settings.models_dir / "metrics.json"
FIG_DIR = settings.models_dir / "figures"
SEED = 42


# Du plus explicable au moins explicable : SHAP exact et probabilités calibrées pour la régression logistique.
PREFERENCE = ["logistic_regression", "bernoulli_nb", "random_forest"]


def candidate_models() -> dict:
    return {
        "logistic_regression": LogisticRegression(max_iter=3000),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=-1),
        "bernoulli_nb": BernoulliNB(alpha=1.0),
    }


def make_explainer(model, background: np.ndarray):
    """Choisit l'explainer SHAP adapté au modèle (exact et rapide pour les modèles linéaires et les arbres)."""
    if isinstance(model, LogisticRegression):
        return shap.LinearExplainer(model, background)
    if isinstance(model, RandomForestClassifier):
        return shap.TreeExplainer(model)
    return shap.Explainer(model.predict_proba, background)  # générique (permutation)


def shap_matrix(explainer, X: np.ndarray, n_classes: int) -> np.ndarray:
    """Renvoie toujours un tableau (n_échantillons, n_variables, n_classes), quelle que soit la version de SHAP."""
    values = explainer(X).values if callable(getattr(explainer, "__call__", None)) else explainer.shap_values(X)
    values = np.asarray(values)
    if values.ndim == 2:                         # cas binaire : une seule sortie
        values = np.stack([-values, values], axis=-1) if n_classes == 2 else values[..., None]
    return values


def robustness(model, X_test: np.ndarray, y_test: np.ndarray, repeats: int = 10) -> dict:
    """Test de robustesse : un vrai patient ne cite pas tous ses symptômes et peut en citer un sans rapport.
    On dégrade donc le jeu de test de deux façons, puis on mesure à nouveau :
      - partial : on ne garde qu'environ la moitié des symptômes présents (au moins un) ;
      - partial_noise : pareil, plus un symptôme ajouté au hasard.
    Moyenne sur plusieurs tirages pour que le résultat ne dépende pas d'un seul tirage."""
    rng = np.random.default_rng(SEED)
    classes = list(model.classes_)
    out = {}
    for scenario in ("partial", "partial_noise"):
        acc, top3 = [], []
        for _ in range(repeats):
            Xd = X_test.copy()
            for i in range(len(Xd)):
                present = np.flatnonzero(Xd[i])
                if len(present) > 1:
                    drop = rng.choice(present, size=len(present) // 2, replace=False)
                    Xd[i, drop] = 0
                if scenario == "partial_noise":
                    absent = np.flatnonzero(Xd[i] == 0)
                    Xd[i, rng.choice(absent)] = 1
            proba = model.predict_proba(Xd)
            acc.append(accuracy_score(y_test, model.classes_[proba.argmax(1)]))
            top3.append(top_k_accuracy_score(y_test, proba, k=min(3, len(classes) - 1), labels=classes))
        out[scenario] = {"accuracy": round(float(np.mean(acc)), 4), "accuracy_std": round(float(np.std(acc)), 4),
                         "top3_accuracy": round(float(np.mean(top3)), 4)}
    return out


def _save_figures(cm, classes, importance, catalog, lang="fr"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    names = [label("diseases", c, lang) for c in classes]
    fig, ax = plt.subplots(figsize=(0.45 * len(classes) + 3, 0.45 * len(classes) + 2))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), names, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)), names, fontsize=8)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title("Matrice de confusion (jeu de test)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    top = importance[:15][::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([label("symptoms", s, lang) for s, _ in top], [v for _, v in top], color="#3F6198")
    ax.set_xlabel("Importance moyenne |SHAP|")
    ax.set_title("Symptômes les plus influents (toutes maladies)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "shap_global_importance.png", dpi=150)
    plt.close(fig)


def train(dataset_path: Path | None = None, save_figures: bool = True) -> dict:
    catalog = load_catalog()
    df = pd.read_csv(dataset_path or settings.dataset_path)
    features = [s for s in catalog["symptoms"] if s in df.columns]
    X = df[features].to_numpy(dtype=np.int8)
    y = df["disease"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    n_splits = int(min(5, pd.Series(y_train).value_counts().min()))
    cv = StratifiedKFold(n_splits=max(2, n_splits), shuffle=True, random_state=SEED)

    # 1) comparaison des modèles en validation croisée (sur le train uniquement)
    comparison = {}
    for name, model in candidate_models().items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=1)
        comparison[name] = {"f1_macro_mean": round(float(scores.mean()), 4), "f1_macro_std": round(float(scores.std()), 4)}
        log.info("%s : F1 macro = %.3f ± %.3f", name, scores.mean(), scores.std())
    # Règle de choix : si plusieurs modèles sont à moins d'un écart-type du meilleur, la différence
    # n'est pas significative ; on prend alors le plus explicable (ordre de PREFERENCE).
    top = max(comparison.values(), key=lambda s: s["f1_macro_mean"])
    tied = [n for n in PREFERENCE if comparison[n]["f1_macro_mean"] >= top["f1_macro_mean"] - top["f1_macro_std"]]
    best_name = tied[0]

    # 2) évaluation finale sur le jeu de test, jamais vu pendant la sélection
    model = candidate_models()[best_name].fit(X_train, y_train)
    proba = model.predict_proba(X_test)
    pred = model.classes_[proba.argmax(1)]
    classes = list(model.classes_)
    cm = confusion_matrix(y_test, pred, labels=classes)
    metrics = {
        "dataset_source": catalog.get("source"),
        "n_samples": int(len(df)), "n_features": len(features), "n_classes": len(classes),
        "n_train": int(len(y_train)), "n_test": int(len(y_test)),
        "model_comparison_cv": comparison, "best_model": best_name, "tied_models": tied,
        "test": {
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "f1_macro": round(float(f1_score(y_test, pred, average="macro")), 4),
            "top3_accuracy": round(float(top_k_accuracy_score(y_test, proba, k=min(3, len(classes) - 1),
                                                              labels=classes)), 4),
        },
        "robustness": robustness(model, X_test, y_test),
        # même test de robustesse pour les trois modèles, pour comparer leur comportement sur des données dégradées
        "robustness_by_model": {n: robustness(m.fit(X_train, y_train), X_test, y_test)
                                for n, m in candidate_models().items()},
        "per_class": classification_report(y_test, pred, output_dict=True, zero_division=0),
        "confusion_matrix": {"labels": classes, "matrix": cm.tolist()},
    }

    # 3) importance globale SHAP : moyenne des |valeurs SHAP| sur le test, toutes classes confondues
    rng = np.random.default_rng(SEED)
    background = X_train[rng.choice(len(X_train), size=min(100, len(X_train)), replace=False)]
    explainer = make_explainer(model, background)
    sample = X_test[: min(300, len(X_test))]
    sv = shap_matrix(explainer, sample, len(classes))
    imp = np.abs(sv).mean(axis=(0, 2))
    importance = sorted(zip(features, imp.tolist()), key=lambda t: -t[1])
    metrics["shap_global_importance"] = [{"symptom": s, "importance": round(v, 5)} for s, v in importance]

    # 4) modèle final ré-entraîné sur toutes les données (plus d'exemples = meilleur modèle en production).
    #    Les métriques ci-dessus restent celles du test, mesurées honnêtement avant ce ré-entraînement.
    final = candidate_models()[best_name].fit(X, y)
    background_all = X[rng.choice(len(X), size=min(100, len(X)), replace=False)]
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "features": features, "name": best_name, "background": background_all}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    if save_figures:
        _save_figures(cm, classes, importance, catalog)
    load_predictor.cache_clear()
    return metrics


class SymptomPredictor:
    def __init__(self, bundle: dict):
        self.model = bundle["model"]
        self.features: list[str] = bundle["features"]
        self.name: str = bundle["name"]
        self.classes = list(self.model.classes_)
        self.explainer = make_explainer(self.model, bundle["background"])
        self.index = {f: i for i, f in enumerate(self.features)}

    def vectorize(self, symptoms: list[str]) -> np.ndarray:
        x = np.zeros((1, len(self.features)), dtype=np.int8)
        for s in symptoms:
            if s in self.index:
                x[0, self.index[s]] = 1
        return x

    def predict(self, symptoms: list[str], lang: str = "fr", top_k: int = 3) -> dict:
        catalog = load_catalog()
        known = [s for s in dict.fromkeys(symptoms) if s in self.index]
        ignored = [s for s in symptoms if s not in self.index]
        alerts = check_red_flags(symptoms, lang=lang)
        if not known:
            return {"predictions": [], "known_symptoms": [], "ignored_symptoms": ignored, "alerts": alerts,
                    "low_confidence": True, "message": LOW_CONFIDENCE[lang], "disclaimer": DISCLAIMER[lang]}

        x = self.vectorize(known)
        proba = self.model.predict_proba(x)[0]
        order = proba.argsort()[::-1][:top_k]

        # Explication SHAP de la maladie la plus probable :
        # valeur > 0 = le symptôme (présent ou absent) pousse vers cette maladie, < 0 = l'en éloigne.
        sv = shap_matrix(self.explainer, x, len(self.classes))[0, :, order[0]]
        contrib = sorted(range(len(self.features)), key=lambda j: -abs(sv[j]))[:8]
        explanation = [{"symptom": self.features[j], "label": label("symptoms", self.features[j], lang),
                        "present": bool(x[0, j]), "shap_value": round(float(sv[j]), 4)}
                       for j in contrib if abs(sv[j]) > 1e-6]

        preds = []
        for i in order:
            did = self.classes[i]
            d = catalog["diseases"].get(did, {})
            urgency = d.get("urgency", "medium")
            preds.append({
                "disease": did, "label": label("diseases", did, lang), "probability": round(float(proba[i]), 4),
                "icd10": d.get("icd10", ""), "urgency": urgency, "urgency_label": URGENCY_LABEL[urgency][lang],
                "description": d.get("description", {}).get(lang, ""),
                "precautions": d.get("precautions", {}).get(lang, []),
                "specialist": d.get("specialist", {}).get(lang, ""),
            })
        low = preds[0]["probability"] < 0.35 or len(known) < 2
        return {
            "model": self.name,
            "known_symptoms": [{"symptom": s, "label": label("symptoms", s, lang)} for s in known],
            "ignored_symptoms": ignored,
            "predictions": preds,
            "explanation": {"disease": preds[0]["disease"], "contributions": explanation},
            "alerts": alerts,
            "low_confidence": low,
            "message": LOW_CONFIDENCE[lang] if low else "",
            "disclaimer": DISCLAIMER[lang],
        }


@lru_cache
def load_predictor() -> SymptomPredictor:
    if not MODEL_PATH.exists():
        log.info("Aucun modèle trouvé : entraînement automatique...")
        train()
    return SymptomPredictor(joblib.load(MODEL_PATH))


def load_metrics() -> dict:
    if not METRICS_PATH.exists():
        load_predictor()
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
