"""
Évaluation de la partie « recherche » (retrieval) du RAG sur le jeu de test jugé de MedQuAD.

Protocole
---------
- Questions : les 104 questions de consommateurs du TREC 2017 LiveQA-Medical (vraies questions envoyées
  à la National Library of Medicine), en version originale (sujet + message, souvent bruitée) et en
  version résumée par les annotateurs du NLM.
- Jugements (qrels) : 2 479 réponses MedQuAD jugées par les auteurs de MedQuAD sur l'échelle de LiveQA :
  1 = incorrecte, 2 = liée, 3 = incomplète, 4 = excellente.
  Pertinent « strict » : score >= 3 ; « large » : score >= 2.
- Corpus : les réponses publiques de MedQuAD (16 407 paires, mais 16 373 identifiants distincts : 34 paires
  partagent un identifiant et ne comptent qu'une fois) + le texte des 1 535 réponses jugées absentes de la
  version publique (sous-ensembles MedlinePlus retirés pour droits d'auteur), soit 17 908 réponses. Sans elles, 60 % des réponses
  pertinentes seraient introuvables et le score serait faussé.
- Métriques à k = 5 : Recall@5 (part des réponses pertinentes retrouvées dans les 5 premières),
  Success@5 (au moins une réponse pertinente dans les 5), et MRR@10 (rang de la première pertinente).
  On ne garde que les questions qui ont au moins une réponse pertinente.

Limite : les jugements viennent d'un « pooling » (seules les réponses renvoyées par certains systèmes ont été
jugées). Une réponse pertinente jamais jugée compte comme non pertinente : les scores sont des bornes basses.

Usage :  python scripts/evaluate_rag.py [--dense]
         (--dense ajoute le modèle sentence-transformers multilingue, s'il est installé)
Sorties : data/eval/rag_results.json et docs/EVALUATION_RAG.md
"""
import argparse
import io
import json
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize as l2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.rag.embeddings import STOPWORDS, LexicalEncoder, prep as prep_app  # noqa: E402
from app.rag.medquad import load_medquad  # noqa: E402
from app.i18n import normalize  # noqa: E402

EVAL = ROOT / "data" / "eval"
QRELS_URL = ("https://raw.githubusercontent.com/abachaa/MedQuAD/577bd37b96c02d1833b2c9eed2de9f96964e96cb/"
             "QA-TestSet-LiveQA-Med-Qrels-2479-Answers.zip")
QUESTIONS_URL = ("https://raw.githubusercontent.com/abachaa/LiveQA_MedicalTask_TREC2017/"
                 "725a2d914e9794afbb897ac2006e3b0c6a7834c4/TestDataset/"
                 "TREC-2017-LiveQA-Medical-Test-Questions-w-summaries.xml")


# ---------------------------------------------------------------- données
def download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as r:
            dest.write_bytes(r.read())
    return dest


def load_qrels() -> tuple[pd.DataFrame, dict]:
    z = zipfile.ZipFile(download(QRELS_URL, EVAL / "qrels.zip"))
    name = lambda pat: next(n for n in z.namelist() if pat in n and not n.startswith("__MACOSX"))  # noqa: E731
    qrels = pd.read_csv(io.BytesIO(z.read(name("qrels"))), sep=r"\s+", header=None, names=["qid", "judgment", "aid"])
    qrels["score"] = qrels["judgment"].str[0].astype(int)
    qrels["aid"] = qrels["aid"].str.replace(".txt", "", regex=False)
    answers = pd.read_csv(io.BytesIO(z.read(name("Answers-retrieved"))))
    texts = {}
    for aid, raw in zip(answers["AnswerID"].str.replace(".txt", "", regex=False), answers["Answer"]):
        q = re.search(r"Question:\s*(.*?)\n", raw)
        a = re.search(r"Answer:\s*(.*)", raw, flags=re.S)
        texts[aid] = {"question": q.group(1).strip() if q else "", "answer": (a.group(1) if a else raw).strip()}
    return qrels, texts


def load_questions() -> pd.DataFrame:
    root = ET.parse(download(QUESTIONS_URL, EVAL / "liveqa_test.xml")).getroot()
    rows = []
    for q in root.iter("NLM-QUESTION"):
        o = q.find("Original-Question")
        subject = (o.findtext("SUBJECT") or "").strip()
        message = (o.findtext("MESSAGE") or "").strip()
        rows.append({"qid": int(q.get("qid").replace("TQ", "")), "original": f"{subject}. {message}",
                     "summary": (q.findtext("NLM-Summary") or "").strip()})
    return pd.DataFrame(rows)


def build_corpus(judged_texts: dict) -> pd.DataFrame:
    docs = {m["id"]: {"question": m["question"], "answer": m["answer"]} for m in load_medquad()}
    if not docs:
        raise SystemExit("MedQuAD absent : lancez d'abord  python scripts/download_medquad.py")
    added = 0
    for aid, t in judged_texts.items():
        if aid not in docs:
            docs[aid] = t
            added += 1
    df = pd.DataFrame([{"id": k, **v} for k, v in docs.items()])
    print(f"Corpus : {len(df)} réponses ({len(df) - added} MedQuAD publiques + {added} réponses jugées ajoutées)")
    return df


# ---------------------------------------------------------------- moteurs de recherche
def prep_words(text: str) -> str:
    return " ".join(w for w in re.findall(r"\w+", normalize(text)) if w not in STOPWORDS)


class BM25:
    """BM25 classique (k1 = 1,2 ; b = 0,75) sur les mots, sans mots vides."""
    def __init__(self, docs, k1=1.2, b=0.75):
        self.cv = CountVectorizer(preprocessor=prep_words, token_pattern=r"\S+")
        tf = self.cv.fit_transform(docs).tocsc().astype(np.float32)
        n, dl = tf.shape[0], np.asarray(tf.sum(1)).ravel()
        df = np.diff(tf.indptr)
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * dl[tf.row] / dl.mean())
        w = tf.data * (k1 + 1) / denom * self.idf[tf.col]
        self.matrix = sparse.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape)

    def scores(self, queries):
        q = (self.cv.transform(queries) > 0).astype(np.float32)
        return (q @ self.matrix.T).toarray()


class Tfidf:
    def __init__(self, docs, analyzer, ngram, max_features=None, preprocessor=None):
        self.v = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram, sublinear_tf=True,
                                 max_features=max_features, preprocessor=preprocessor or prep_words,
                                 token_pattern=r"\S+" if analyzer == "word" else None, dtype=np.float32)
        self.matrix = self.v.fit_transform(docs)

    def scores(self, queries):
        return (self.v.transform(queries) @ self.matrix.T).toarray()


class Hybrid:
    """Fusion des rangs (Reciprocal Rank Fusion, k = 60) de plusieurs moteurs : robuste et sans réglage."""
    def __init__(self, engines):
        self.engines = engines

    def scores(self, queries):
        total = None
        for e in self.engines:
            s = e.scores(queries)
            ranks = np.argsort(np.argsort(-s, axis=1), axis=1)
            rrf = 1.0 / (60 + ranks + 1)
            total = rrf if total is None else total + rrf
        return total


class AppHybrid:
    """Exactement la représentation de l'application (LexicalEncoder, hashing 2^20) + fusion RRF."""
    def __init__(self, docs):
        self.lex = LexicalEncoder(load=False)
        self.lex.fit(docs, save=False)
        self.bm25, self.chars = self.lex.encode_documents(docs)

    def scores(self, queries):
        rows = []
        for q in queries:
            qw, qc = self.lex.encode_query(q)
            per = []
            for m, v in ((self.bm25, qw), (self.chars, qc)):
                s = (m @ v.T).toarray().ravel()
                ranks = np.argsort(np.argsort(-s))
                per.append(1.0 / (60 + ranks + 1))
            rows.append(per[0] + per[1])
        return np.vstack(rows)


class Dense:
    def __init__(self, docs, model):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(model)
        self.matrix = self.m.encode(docs, normalize_embeddings=True, batch_size=64, show_progress_bar=True)

    def scores(self, queries):
        return self.m.encode(queries, normalize_embeddings=True) @ self.matrix.T


# ---------------------------------------------------------------- métriques
def evaluate(scores: np.ndarray, qids: list[int], ids: np.ndarray, qrels: pd.DataFrame, min_score: int) -> dict:
    rel = qrels[qrels["score"] >= min_score].groupby("qid")["aid"].apply(set).to_dict()
    recall, success, mrr, n = [], [], [], 0
    for row, qid in enumerate(qids):
        relevant = rel.get(qid)
        if not relevant:
            continue
        n += 1
        top = ids[np.argsort(-scores[row])[:10]]
        hits5 = len(relevant & set(top[:5]))
        recall.append(hits5 / len(relevant))
        success.append(float(hits5 > 0))
        first = next((i for i, a in enumerate(top, start=1) if a in relevant), None)
        mrr.append(1.0 / first if first else 0.0)
    return {"n_questions": n, "recall@5": round(float(np.mean(recall)), 4),
            "success@5": round(float(np.mean(success)), 4), "mrr@10": round(float(np.mean(mrr)), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", action="store_true", help="ajouter sentence-transformers (si installé)")
    args = ap.parse_args()

    qrels, judged = load_qrels()
    questions = load_questions()
    corpus = build_corpus(judged)
    ids = corpus["id"].to_numpy()
    qa_text = (corpus["question"] + "\n" + corpus["answer"]).tolist()
    a_text = corpus["answer"].tolist()

    t0 = time.time()
    engines = {
        "BM25 (mots, question + réponse)": lambda: BM25(qa_text),
        "BM25 (mots, réponse seule)": lambda: BM25(a_text),
        "TF-IDF mots 1-2 (question + réponse)": lambda: Tfidf(qa_text, "word", (1, 2)),
        "TF-IDF caractères 3-5, 4 096 dim. (ancien réglage de l'app)": lambda: Tfidf(
            qa_text, "char_wb", (3, 5), 4096, prep_app),
        "TF-IDF caractères 3-5, vocabulaire complet": lambda: Tfidf(qa_text, "char_wb", (3, 5), None,
                                                                    prep_app),
    }
    built = {}
    for name, make in engines.items():
        built[name] = make()
        print(f"  index « {name} » construit ({time.time() - t0:.0f} s)")
    built["Hybride RRF (BM25 + TF-IDF caractères)"] = Hybrid([
        built["BM25 (mots, question + réponse)"], built["TF-IDF caractères 3-5, vocabulaire complet"]])
    built["App : hybride BM25 + caractères (hashing 2^20, réglage actuel)"] = AppHybrid(qa_text)
    print(f"  index de l'application construit ({time.time() - t0:.0f} s)")
    if args.dense:
        from app.config import settings
        built[f"Dense : {settings.embedding_model.split('/')[-1]}"] = Dense(qa_text, settings.embedding_model)

    results = []
    for name, engine in built.items():
        for qkind in ("original", "summary"):
            s = engine.scores(questions[qkind].tolist())
            for label, min_score in (("strict (>= 3)", 3), ("large (>= 2)", 2)):
                r = evaluate(s, questions["qid"].tolist(), ids, qrels, min_score)
                results.append({"engine": name, "questions": qkind, "relevance": label, **r})
                print(f"{name:62s} {qkind:9s} {label:13s} R@5={r['recall@5']:.3f} "
                      f"S@5={r['success@5']:.3f} MRR={r['mrr@10']:.3f} (n={r['n_questions']})")

    scope = evaluate_scope(questions)
    EVAL.mkdir(parents=True, exist_ok=True)
    (EVAL / "rag_results.json").write_text(json.dumps({"corpus_size": len(corpus), "results": results,
                                                       "scope": scope}, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(results, len(corpus), scope)


def evaluate_scope(questions: pd.DataFrame) -> dict:
    """Partie 2 : le chatbot sait-il dire « je n'ai pas trouvé » à bon escient ?
    On utilise le vrai pipeline de l'application (index déjà construit avec ingest_knowledge.py).
    - questions LiveQA (toutes médicales) : taux de refus. Attention, le seuil anglais a été choisi en
      regardant la courbe calculée ici : ce taux est donc optimiste ;
    - jeu de calibration data/eval_sets/scope_questions.json (45 médicales, 45 hors sujet, FR/EN/AR),
      qui a servi à choisir les seuils : ses résultats sont donc optimistes."""
    from app.rag import chain, vectorstore
    if vectorstore.count() == 0:
        print("Index de l'application vide : partie 2 ignorée (lancez ingest_knowledge.py).")
        return {}
    out = {}
    for kind in ("original", "summary"):
        accepted = sum(bool(chain.retrieve(q, "en")) for q in questions[kind])
        out[f"liveqa_{kind}_false_refusal"] = round(1 - accepted / len(questions), 4)
    sets = json.loads((ROOT / "data" / "eval_sets" / "scope_questions.json").read_text(encoding="utf-8"))

    # courbe de compromis pour l'anglais : cosinus du meilleur passage, comme dans chain.retrieve
    def best(q):
        h = vectorstore.search(q, k=1, lang="en") or vectorstore.search(q, k=1)
        return h[0]["char_score"] if h else 0.0
    live = np.array([best(q) for q in questions["original"]])
    off = np.array([best(q) for q in sets["off_topic"]["en"]])
    out["curve_en"] = [{"threshold": t, "liveqa_false_refusal": round(float((live < t).mean()), 4),
                        "off_topic_accepted": round(float((off >= t).mean()), 4)}
                       for t in (0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.25)]
    for kind, by_lang in sets.items():
        for lang, qs in by_lang.items():
            out[f"calib_{kind}_{lang}_accepted"] = round(sum(bool(chain.retrieve(q, lang)) for q in qs) / len(qs), 4)
    for k, v in out.items():
        if not isinstance(v, list):
            print(f"  {k:40s} {v:.3f}")
    return out


def write_markdown(results, corpus_size, scope):
    df = pd.DataFrame(results)
    strict = df[df["relevance"] == "strict (>= 3)"].pivot_table(
        index="engine", columns="questions", values=["recall@5", "success@5", "mrr@10"], sort=False)
    lines = [
        "# Évaluation du retrieval (MedQuAD, questions TREC 2017 LiveQA-Medical)",
        "",
        "Fichier généré par `python scripts/evaluate_rag.py`. Protocole détaillé en tête du script.",
        "",
        f"Corpus : {corpus_size} réponses (réponses publiques de MedQuAD + réponses jugées absentes de la version publique). "
        "Pertinence stricte : réponses jugées « incomplète » ou « excellente » (score >= 3), soit 78 questions sur 104 évaluables.",
        "",
        "Le moteur de l'application a été choisi en comparant ces résultats : son score est donc légèrement optimiste.",
        "",
        "| Moteur | Recall@5 (question originale) | Recall@5 (question résumée) | Success@5 (résumée) | MRR@10 (résumée) |",
        "|---|---|---|---|---|",
    ]
    for eng, row in strict.iterrows():
        lines.append(f"| {eng} | {row[('recall@5', 'original')]:.3f} | {row[('recall@5', 'summary')]:.3f} | "
                     f"{row[('success@5', 'summary')]:.3f} | {row[('mrr@10', 'summary')]:.3f} |")
    lines += ["", "Résultats complets (pertinence large incluse) : `data/eval/rag_results.json`.", ""]
    if scope:
        lines += [
            "## Détection des questions hors du champ de la base", "",
            "| Mesure | Valeur |", "|---|---|",
            f"| Refus, 104 questions LiveQA originales (toutes médicales) | {scope['liveqa_original_false_refusal']:.1%} |",
            f"| Refus, 104 questions LiveQA résumées | {scope['liveqa_summary_false_refusal']:.1%} |",
        ]
        for lang in ("fr", "en", "ar"):
            lines.append(f"| Calibration {lang.upper()} : questions médicales acceptées / hors sujet acceptées | "
                         f"{scope[f'calib_medical_{lang}_accepted']:.0%} / {scope[f'calib_off_topic_{lang}_accepted']:.0%} |")
        lines += ["", "Attention : le jeu de calibration a servi à fixer les seuils, et le seuil anglais (0,16) a été choisi "
                  "en regardant la courbe ci-dessous, donc sur LiveQA aussi. Ces chiffres sont optimistes ; une mesure "
                  "sans biais demanderait un troisième jeu de questions, jamais regardé. Une partie des refus LiveQA "
                  "peut aussi être justifiée : certaines questions n'ont aucune réponse pertinente dans la base.", "",
                  "### Compromis en anglais (questions LiveQA originales / 15 questions hors sujet)", "",
                  "| Seuil | Refus à tort (LiveQA) | Hors sujet accepté |", "|---|---|---|"]
        for c in scope["curve_en"]:
            lines.append(f"| {c['threshold']:.2f} | {c['liveqa_false_refusal']:.1%} | {c['off_topic_accepted']:.1%} |")
        lines.append("")
    (ROOT / "docs" / "EVALUATION_RAG.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    if "--markdown-only" in sys.argv:        # régénère docs/EVALUATION_RAG.md depuis le dernier résultat
        saved = json.loads((EVAL / "rag_results.json").read_text(encoding="utf-8"))
        write_markdown(saved["results"], saved["corpus_size"], saved.get("scope", {}))
    else:
        main()
