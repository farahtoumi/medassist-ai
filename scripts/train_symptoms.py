"""Entraîne le modèle d'analyse de symptômes et affiche les résultats.

Usage :  python scripts/train_symptoms.py
Sorties : models/symptom_model.joblib, models/metrics.json, models/figures/*.png
"""
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.symptoms.model import METRICS_PATH, train  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")

if __name__ == "__main__":
    m = train()
    print("\nComparaison (validation croisée, F1 macro sur le train) :")
    for name, s in m["model_comparison_cv"].items():
        flag = "  <- retenu" if name == m["best_model"] else ""
        print(f"  {name:22s} {s['f1_macro_mean']:.3f} ± {s['f1_macro_std']:.3f}{flag}")
    if len(m["tied_models"]) > 1:
        print(f"  (écarts < 1 écart-type entre {', '.join(m['tied_models'])} : on garde le plus explicable)")
    t = m["test"]
    print(f"\nJeu de test ({m['n_test']} patients, {m['n_classes']} maladies) :")
    print(f"  accuracy = {t['accuracy']:.3f} | F1 macro = {t['f1_macro']:.3f} | top-3 accuracy = {t['top3_accuracy']:.3f}")
    r = m["robustness"]
    print("\nTest de robustesse (patients qui ne citent qu'environ la moitié de leurs symptômes) :")
    print(f"  moitié des symptômes          : accuracy = {r['partial']['accuracy']:.3f} | top-3 = {r['partial']['top3_accuracy']:.3f}")
    print(f"  moitié + 1 symptôme au hasard : accuracy = {r['partial_noise']['accuracy']:.3f} | top-3 = {r['partial_noise']['top3_accuracy']:.3f}")
    print("\nSymptômes les plus influents (SHAP) :",
          ", ".join(d["symptom"] for d in m["shap_global_importance"][:8]))
    print(f"\nMétriques complètes : {METRICS_PATH}")
