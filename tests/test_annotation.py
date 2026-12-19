"""Tests du module d'annotation : positions exactes, BIO, formats d'outils, accord inter-annotateurs."""
from app.annotation import core


def spans(text):
    return [(text[s:e], lab) for s, e, lab in core.preannotate(text)]


def test_offsets_point_to_original_text():
    t = "Fièvre élevée et toux, suspicion de pneumonie ; paracétamol."
    assert spans(t) == [("Fièvre élevée", "SYMPTOM"), ("toux", "SYMPTOM"), ("pneumonie", "DISEASE"),
                        ("paracétamol", "DRUG")]


def test_arabic_and_prefix():
    t = "حمى وقشعريرة بعد السفر، يجب استبعاد الملاريا."
    found = spans(t)
    assert ("قشعريرة", "SYMPTOM") in found and ("الملاريا", "DISEASE") in found


def test_disease_beats_symptom_inside():
    assert spans("Fièvre typhoïde probable") == [("Fièvre typhoïde", "DISEASE")]


def test_bio_tags():
    rec = {"id": 1, "text": "On prescrit de l'amoxicilline.", "label": [[17, 29, "DRUG"]]}
    bio = core.to_bio(rec)
    assert dict(zip(bio["tokens"], bio["ner_tags"]))["amoxicilline"] == "B-DRUG"
    multi = core.to_bio({"id": 2, "text": "fièvre élevée", "label": [[0, 13, "SYMPTOM"]]})
    assert multi["ner_tags"] == ["B-SYMPTOM", "I-SYMPTOM"]


def test_label_studio_round_trip():
    recs = core.preannotate_records([{"id": 7, "text": "Cough and wheezing, asthma.", "lang": "en"}])
    back = core.from_label_studio(core.to_label_studio(recs))
    assert back[0]["label"] == recs[0]["label"]


def test_doccano_entities_format():
    r = core.normalize_doccano({"id": 1, "text": "toux", "entities": [
        {"start_offset": 0, "end_offset": 4, "label": "SYMPTOM"}]})
    assert r["label"] == [[0, 4, "SYMPTOM"]]


def test_agreement():
    a = [{"id": 1, "text": "fièvre et toux", "label": [[0, 6, "SYMPTOM"], [10, 14, "SYMPTOM"]]}]
    same = core.agreement(a, a)
    assert same["token_kappa"] == 1.0 and same["entity"]["f1"] == 1.0
    b = [{"id": 1, "text": "fièvre et toux", "label": [[0, 6, "SYMPTOM"]]}]
    partial = core.agreement(a, b)
    assert partial["entity"]["precision"] == 0.5 and partial["entity"]["recall"] == 1.0
