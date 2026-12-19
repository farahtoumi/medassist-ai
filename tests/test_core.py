"""Tests des briques de base : langue, extraction de symptômes, alertes d'urgence, modèle."""
from app.catalog import check_red_flags, extract_symptoms
from app.i18n import detect_language, normalize
from app.symptoms.model import load_metrics, load_predictor


def test_detect_language():
    assert detect_language("J'ai mal à la tête depuis hier") == "fr"
    assert detect_language("I have a headache and fever") == "en"
    assert detect_language("عندي صداع وحمى") == "ar"


def test_normalize_removes_accents_and_tashkeel():
    assert normalize("Fièvre  Élevée") == "fievre elevee"
    assert normalize("حُمّى") == normalize("حمى")


def test_extract_symptoms_three_languages():
    assert set(extract_symptoms("j'ai de la fièvre élevée et mal au ventre")) == {"high_fever", "abdominal_pain"}
    assert set(extract_symptoms("I have a sore throat and a runny nose")) == {"sore_throat", "runny_nose"}
    assert set(extract_symptoms("عندي سعال وصداع")) == {"cough", "headache"}


def test_longest_match_wins():
    # « fièvre élevée » ne doit pas aussi compter comme « fièvre »
    assert extract_symptoms("fièvre élevée") == ["high_fever"]


def test_red_flags():
    assert check_red_flags(["chest_pain", "breathlessness"], lang="fr")
    assert check_red_flags(["stiff_neck", "high_fever"], lang="en")
    assert not check_red_flags(["cough", "runny_nose"], lang="fr")
    assert check_red_flags(text="j'ai une douleur thoracique", lang="fr")
    assert check_red_flags(text="أفكر في الانتحار", lang="ar")


def test_model_quality_and_selection_rule():
    m = load_metrics()
    assert m["test"]["f1_macro"] > 0.85
    assert m["test"]["top3_accuracy"] > 0.95
    assert m["best_model"] in m["tied_models"]


def test_prediction_and_shap_explanation():
    p = load_predictor()
    r = p.predict(["high_fever", "joint_pain", "pain_behind_eyes", "skin_rash"], lang="fr", top_k=3)
    assert r["predictions"][0]["disease"] == "dengue"
    assert len(r["predictions"]) == 3
    probs = [x["probability"] for x in r["predictions"]]
    assert probs == sorted(probs, reverse=True)
    contrib = r["explanation"]["contributions"]
    assert contrib and any(c["symptom"] == "joint_pain" and c["shap_value"] > 0 for c in contrib)


def test_prediction_unknown_symptoms():
    r = load_predictor().predict(["not_a_symptom"], lang="en")
    assert r["predictions"] == [] and r["low_confidence"]


def test_robustness_metrics_present():
    m = load_metrics()
    for name in ("logistic_regression", "random_forest", "bernoulli_nb"):
        r = m["robustness_by_model"][name]
        assert 0 < r["partial_noise"]["accuracy"] <= r["partial"]["top3_accuracy"] <= 1
    # retirer des symptômes ne peut pas améliorer le score sur le test complet
    assert m["robustness"]["partial"]["accuracy"] <= m["test"]["accuracy"]


def test_stroke_rule_with_any_only():
    assert check_red_flags(["weakness_of_one_body_side"], lang="fr")
