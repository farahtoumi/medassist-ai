"""
Base vectorielle Qdrant : découpage des fiches, indexation et recherche hybride.

Chaque morceau de texte est stocké avec 2 ou 3 vecteurs nommés :
  - "bm25"  (creux)  : poids BM25 des mots ;
  - "chars" (creux)  : TF-IDF des n-grammes de caractères, normalisé (score = cosinus entre 0 et 1) ;
  - "dense" (dense)  : embedding multilingue, seulement si sentence-transformers est installé.
Une recherche interroge chaque vecteur, puis fusionne les classements par Reciprocal Rank Fusion :
score(doc) = somme sur les moteurs de 1 / (60 + rang). Les scores bruts n'ont pas la même échelle
d'un moteur à l'autre ; les rangs, si. C'est la combinaison qui a eu le meilleur Recall@5 dans l'évaluation.

Deux moteurs de stockage :
  - Qdrant (serveur Docker ou Qdrant Cloud, QDRANT_URL défini), ou Qdrant embarqué tant que la base reste
    petite (fiches seules) ;
  - un index en mémoire (matrices creuses scipy) quand on est en mode embarqué ET que MedQuAD est chargé.
    Le mode embarqué de qdrant-client n'est pas prévu au-delà de 20 000 points (avertissement officiel) :
    avec MedQuAD (27 000 morceaux) une requête y prenait plus de 5 secondes, contre quelques dizaines de
    millisecondes en mémoire. Pour utiliser Qdrant avec MedQuAD : docker compose (QDRANT_URL).
"""
import atexit
import json
import logging
import re
import threading
import uuid
from pathlib import Path

from langchain_core.documents import Document
import numpy as np
from qdrant_client import QdrantClient, models
from scipy import sparse

from ..config import settings
from .embeddings import get_dense, get_lexical
from .medquad import SOURCE_NAMES, load_medquad, split_answer

log = logging.getLogger(__name__)
_client: QdrantClient | None = None
_lock = threading.Lock()
RRF_K = 60
LOCAL_QDRANT_MAX = 20000
INFO_PATH = settings.models_dir / "index_info.json"
MEM_DIR = settings.models_dir / "memory_index"


def get_client() -> QdrantClient:
    """Qdrant serveur/Cloud si QDRANT_URL est défini, sinon Qdrant embarqué dans un dossier local."""
    global _client
    with _lock:
        if _client is None:
            if settings.qdrant_url:
                _client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=120)
            else:
                Path(settings.qdrant_path).mkdir(parents=True, exist_ok=True)
                try:
                    _client = QdrantClient(path=settings.qdrant_path)
                except RuntimeError as exc:
                    # Qdrant embarqué n'accepte qu'un seul processus à la fois (verrou sur le dossier)
                    raise RuntimeError(
                        "Le dossier Qdrant local est déjà utilisé (sans doute par l'API qui tourne). "
                        "Arrêtez l'API, ou réindexez via POST /rag/ingest, ou utilisez un serveur Qdrant "
                        "(QDRANT_URL, par exemple avec docker compose).") from exc
        return _client


@atexit.register
def _close_client():
    # fermeture propre à l'arrêt (évite un message d'erreur de qdrant-client à la sortie de Python)
    if _client is not None:
        try:
            _client.close()
        except Exception:
            pass


def collection_name() -> str:
    # une collection par configuration : avec ou sans vecteur dense
    return f"{settings.qdrant_collection}_{'hybrid_dense' if get_dense() else 'hybrid'}"


# ------------------------------------------------------------------ documents
def load_documents(folder: Path | None = None, include_medquad: bool | None = None) -> list[Document]:
    """Fiches Markdown data/knowledge/<langue>/*.md découpées par section, plus MedQuAD s'il est téléchargé."""
    folder = folder or settings.knowledge_dir
    docs = []
    for path in sorted(folder.rglob("*.md")):
        lang = path.parent.name if path.parent.name in ("fr", "en", "ar") else "en"
        text = path.read_text(encoding="utf-8")
        title_match = re.match(r"#\s+(.+)", text)
        title = title_match.group(1).strip() if title_match else path.stem
        origin = "Kaggle — Disease Symptom Prediction" if path.stem.startswith("kaggle_") else "MedAssist-AI"
        # Une section par « ## » ; chaque morceau reprend le titre (« Conseils » seul ne veut rien dire).
        for i, part in enumerate(re.split(r"\n(?=## )", text)):
            body = part.strip() if i == 0 else f"# {title}\n{part.strip()}"
            if len(body) >= 20:
                docs.append(Document(page_content=body, metadata={
                    "source": f"{lang}/{path.name}", "title": title, "lang": lang, "doc_id": path.stem,
                    "chunk": i, "url": "", "origin": origin}))
    if include_medquad if include_medquad is not None else settings.include_medquad:
        for qa in load_medquad():
            for i, chunk in enumerate(split_answer(qa["answer"])):
                docs.append(Document(page_content=f"# {qa['question']}\n{chunk}", metadata={
                    "source": f"MedQuAD/{qa['source']}", "title": qa["question"], "lang": "en",
                    "doc_id": qa["id"], "chunk": i, "url": qa["url"],
                    "origin": f"MedQuAD — {SOURCE_NAMES.get(qa['source'], qa['source'])}"}))
    return docs


def _sparse(row) -> models.SparseVector:
    return models.SparseVector(indices=row.indices.tolist(), values=row.data.tolist())


def _index_info() -> dict:
    return json.loads(INFO_PATH.read_text(encoding="utf-8")) if INFO_PATH.exists() else {}


def ingest(folder: Path | None = None, recreate: bool = True, batch: int = 512) -> dict:
    global _memory
    lex, dense = get_lexical(), get_dense()
    docs = load_documents(folder)
    if not docs:
        raise ValueError("Aucune fiche trouvée dans data/knowledge/")
    texts = [d.page_content for d in docs]
    lex.fit(texts)                                    # IDF et longueur moyenne appris sur toute la base
    backend = "qdrant" if settings.qdrant_url or len(docs) <= LOCAL_QDRANT_MAX else "memory"
    if backend == "qdrant":
        _ingest_qdrant(docs, texts, recreate, batch)
    else:
        log.warning("%d morceaux : index en mémoire (Qdrant embarqué limité à %d points). "
                    "Pour Qdrant avec MedQuAD, utilisez docker compose (QDRANT_URL).", len(docs), LOCAL_QDRANT_MAX)
        _memory = MemoryIndex.build(docs, texts)
    n_medquad = sum(1 for d in docs if d.metadata["source"].startswith("MedQuAD"))
    info = {"backend": backend, "collection": collection_name(), "chunks": len(docs), "medquad_chunks": n_medquad,
            "documents": len({(d.metadata["source"], d.metadata["doc_id"]) for d in docs}),
            "dense": dense is not None}
    INFO_PATH.parent.mkdir(parents=True, exist_ok=True)
    INFO_PATH.write_text(json.dumps(info), encoding="utf-8")
    log.info("Indexé %d morceaux (%s, dont %d MedQuAD)", len(docs), backend, n_medquad)
    return info


def _ingest_qdrant(docs, texts, recreate, batch):
    client, lex, dense = get_client(), get_lexical(), get_dense()
    name = collection_name()
    if recreate and client.collection_exists(name):
        client.delete_collection(name)
    if not client.collection_exists(name):
        client.create_collection(
            name,
            vectors_config={"dense": models.VectorParams(size=dense.dim, distance=models.Distance.COSINE)} if dense else {},
            sparse_vectors_config={"bm25": models.SparseVectorParams(), "chars": models.SparseVectorParams()})
        if settings.qdrant_url:   # index de champ (mode serveur uniquement) pour filtrer vite par langue
            client.create_payload_index(name, "lang", models.PayloadSchemaType.KEYWORD)
    for start in range(0, len(docs), batch):
        part = docs[start:start + batch]
        bm25, chars = lex.encode_documents(texts[start:start + batch])
        dense_vecs = dense.embed_documents(texts[start:start + batch]) if dense else None
        points = []
        for j, d in enumerate(part):
            vector = {"bm25": _sparse(bm25.getrow(j)), "chars": _sparse(chars.getrow(j))}
            if dense_vecs:
                vector["dense"] = dense_vecs[j]
            pid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{d.metadata['source']}#{d.metadata['doc_id']}#{d.metadata['chunk']}"))
            points.append(models.PointStruct(id=pid, vector=vector, payload={"text": d.page_content, **d.metadata}))
        client.upsert(name, points=points, wait=True)


class MemoryIndex:
    """Même recherche hybride que dans Qdrant, mais avec des produits matriciels creux (scipy)."""

    def __init__(self, bm25, chars, dense_m, payloads):
        self.bm25, self.chars, self.dense, self.payloads = bm25, chars, dense_m, payloads
        self.langs = np.array([p["lang"] for p in payloads])

    @classmethod
    def build(cls, docs, texts):
        lex, dense = get_lexical(), get_dense()
        bm25, chars = lex.encode_documents(texts)
        dense_m = np.asarray(dense.embed_documents(texts), dtype=np.float16) if dense else None
        payloads = [{"text": d.page_content, **d.metadata} for d in docs]
        MEM_DIR.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(MEM_DIR / "bm25.npz", bm25.tocsr())
        sparse.save_npz(MEM_DIR / "chars.npz", chars.tocsr())
        if dense_m is not None:
            np.save(MEM_DIR / "dense.npy", dense_m)
        with open(MEM_DIR / "payloads.jsonl", "w", encoding="utf-8") as f:
            for p in payloads:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        return cls(bm25.tocsr(), chars.tocsr(), dense_m, payloads)

    @classmethod
    def load(cls):
        with open(MEM_DIR / "payloads.jsonl", encoding="utf-8") as f:
            payloads = [json.loads(line) for line in f]
        dense_path = MEM_DIR / "dense.npy"
        return cls(sparse.load_npz(MEM_DIR / "bm25.npz"), sparse.load_npz(MEM_DIR / "chars.npz"),
                   np.load(dense_path) if dense_path.exists() else None, payloads)

    def rankings(self, queries: dict, lang: str | None, pool: int) -> dict:
        mask = (self.langs == lang) if lang else None
        out = {}
        for using, q in queries.items():
            if using == "dense":
                if self.dense is None:
                    continue
                scores = self.dense.astype(np.float32) @ np.asarray(q, dtype=np.float32)
            else:
                scores = (getattr(self, using) @ q.T).toarray().ravel()
            if mask is not None:
                scores = np.where(mask, scores, -np.inf)
            top = np.argpartition(-scores, min(pool, len(scores) - 1))[:pool]
            top = top[np.argsort(-scores[top])]
            out[using] = [(int(i), float(scores[i])) for i in top if np.isfinite(scores[i]) and scores[i] > 0]
        return out


_memory: MemoryIndex | None = None


def _get_memory() -> MemoryIndex | None:
    global _memory
    if _memory is None and (MEM_DIR / "payloads.jsonl").exists():
        _memory = MemoryIndex.load()
    return _memory


def count() -> int:
    info = _index_info()
    if info.get("backend") == "memory":
        return info.get("chunks", 0) if (MEM_DIR / "payloads.jsonl").exists() else 0
    client, name = get_client(), collection_name()
    return client.count(name).count if client.collection_exists(name) else 0


def backend() -> str:
    return _index_info().get("backend", "qdrant")


def search(query: str, k: int = 4, lang: str | None = None, pool: int = 30) -> list[dict]:
    """Recherche hybride. Chaque résultat contient le score RRF (« score ») et le cosinus des caractères
    (« char_score »), ce dernier servant à décider si la base contient vraiment la réponse."""
    lex, dense = get_lexical(), get_dense()
    if not lex.fitted or count() == 0:
        return []
    q_words, q_chars = lex.encode_query(query)
    fused: dict = {}

    def add(key, payload, rank, using, score):
        entry = fused.setdefault(key, {"payload": payload, "rrf": 0.0, "char_score": 0.0})
        entry["rrf"] += 1.0 / (RRF_K + rank)
        if using == "chars":
            entry["char_score"] = score

    if backend() == "memory":
        mem = _get_memory()
        queries = {"chars": q_chars}
        if q_words.nnz:
            queries["bm25"] = q_words
        if dense:
            queries["dense"] = dense.embed_query(query)
        for using, ranked in mem.rankings(queries, lang, pool).items():
            for rank, (i, score) in enumerate(ranked, start=1):
                add(i, mem.payloads[i], rank, using, score)
    else:
        client, name = get_client(), collection_name()
        flt = models.Filter(must=[models.FieldCondition(key="lang", match=models.MatchValue(value=lang))]) if lang else None
        queries = {"chars": _sparse(q_chars.getrow(0))}
        if q_words.nnz:
            queries["bm25"] = _sparse(q_words.getrow(0))
        if dense:
            queries["dense"] = dense.embed_query(query)
        for using, q in queries.items():
            res = client.query_points(name, query=q, using=using, limit=pool, query_filter=flt, with_payload=True)
            for rank, p in enumerate(res.points, start=1):
                add(p.id, p.payload, rank, using, float(p.score))

    ranked = sorted(fused.values(), key=lambda e: -e["rrf"])[:k]
    return [{"score": round(e["rrf"], 5), "char_score": round(e["char_score"], 4), **e["payload"]} for e in ranked]
