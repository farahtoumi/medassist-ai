"""
Représentations des textes pour la recherche (Module 1).

Le moteur de recherche est **hybride**, parce que l'évaluation sur MedQuAD (docs/EVALUATION_RAG.md)
a montré qu'aucune représentation seule n'est la meilleure partout :
  - BM25 sur les mots : excellent quand la question reprend les termes médicaux exacts ;
  - TF-IDF sur les n-grammes de caractères (3 à 5) : tolère les fautes, les pluriels, les préfixes arabes ;
  - (optionnel) embeddings denses multilingues sentence-transformers : relient une question en arabe
    ou en français à une fiche en anglais.
Les classements de ces moteurs sont fusionnés par Reciprocal Rank Fusion (voir vectorstore.py).

Les deux représentations lexicales sont des vecteurs **creux** (sparse) stockés tels quels dans Qdrant.
On utilise le « hashing trick » (2^20 dimensions) : pas de vocabulaire géant à sauvegarder,
seulement les poids IDF appris sur la base (models/lexical_encoder.joblib, quelques Mo).
"""
import logging
import re

import joblib
import numpy as np
from langchain_core.embeddings import Embeddings
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer

from ..config import settings
from ..i18n import normalize

log = logging.getLogger(__name__)
N_FEATURES = 2 ** 20

# Mots vides FR/EN/AR (déjà normalisés : sans accents ni hamza).
STOPWORDS = set("""
le la les un une des du de d l et ou a au aux en dans sur pour par avec sans ce cet cette ces que qui quoi
quel quelle quels quelles est sont etre j ai je tu il elle nous vous ils elles me mon ma mes son sa ses
ne pas plus tres comment pourquoi faire fait peut on y se s qu c n chez
the a an of and or to in on for with without is are be was what which how why do does i you he she it
we they my your his her its our their this that these those can should when
في من على الى عن مع هل ما ماذا كيف لماذا هو هي هذا هذه ان او و ثم التي الذي عند
""".split())


def prep(text: str) -> str:
    """Normalisation commune : minuscules, sans accents ni tashkeel, sans mots vides."""
    return " ".join(w for w in re.findall(r"\w+", normalize(text)) if w not in STOPWORDS)


class LexicalEncoder:
    """BM25 (mots) + TF-IDF (n-grammes de caractères), en vecteurs creux."""
    path = settings.models_dir / "lexical_encoder.joblib"

    def __init__(self, k1: float = 1.2, b: float = 0.75, load: bool = True):
        self.k1, self.b = k1, b
        self._words = HashingVectorizer(analyzer="word", token_pattern=r"\S+", preprocessor=prep,
                                        n_features=N_FEATURES, alternate_sign=False, norm=None)
        self._chars = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), preprocessor=prep,
                                        n_features=N_FEATURES, alternate_sign=False, norm=None)
        self.word_idf = self.char_idf = None
        self.avgdl = 1.0
        if load and self.path.exists():
            self.word_idf, self.char_idf, self.avgdl = joblib.load(self.path)

    @property
    def fitted(self) -> bool:
        return self.word_idf is not None

    @staticmethod
    def _idf(counts: sparse.csr_matrix, smooth_bm25: bool) -> np.ndarray:
        n = counts.shape[0]
        df = np.bincount(counts.indices, minlength=counts.shape[1]).astype(np.float32)
        if smooth_bm25:
            return np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        return (np.log((1 + n) / (1 + df)) + 1).astype(np.float32)

    def fit(self, texts: list[str], save: bool = True) -> None:
        w = self._words.transform(texts)
        self.word_idf = self._idf(w, smooth_bm25=True)
        self.avgdl = float(w.sum(1).mean()) or 1.0
        self.char_idf = self._idf(self._chars.transform(texts), smooth_bm25=False)
        if save:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump((self.word_idf, self.char_idf, self.avgdl), self.path)

    def _char_tfidf(self, texts):
        c = self._chars.transform(texts).tocsr().astype(np.float32)
        c.data = 1 + np.log(c.data)                                   # tf sous-linéaire
        c = c.multiply(self.char_idf).tocsr()
        norms = np.sqrt(np.asarray(c.multiply(c).sum(1)).ravel())
        norms[norms == 0] = 1
        return sparse.diags(1 / norms) @ c                            # norme L2 -> produit scalaire = cosinus

    def encode_documents(self, texts: list[str]):
        """Renvoie (BM25, TF-IDF caractères) pour chaque document, en matrices creuses."""
        w = self._words.transform(texts).tocsr().astype(np.float32)
        dl = np.asarray(w.sum(1)).ravel()
        w = w.tocoo()
        denom = w.data + self.k1 * (1 - self.b + self.b * dl[w.row] / self.avgdl)
        weights = w.data * (self.k1 + 1) / denom * self.word_idf[w.col]
        bm25 = sparse.csr_matrix((weights, (w.row, w.col)), shape=w.shape)
        return bm25, self._char_tfidf(texts)

    def encode_query(self, text: str):
        """Requête BM25 = indicatrice des mots (le score devient la somme BM25) ; caractères = TF-IDF L2."""
        q = self._words.transform([text]).tocsr()
        q.data[:] = 1.0
        return q.astype(np.float32), self._char_tfidf([text])


class SentenceTransformerEmbeddings(Embeddings):
    """Embeddings denses multilingues (interface LangChain). Optionnels : requirements-embeddings.txt."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # import tardif : dépendance optionnelle
        self._model = SentenceTransformer(model_name)
        self.dim = self._model.get_sentence_embedding_dimension()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._model.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


_lexical: LexicalEncoder | None = None
_dense: SentenceTransformerEmbeddings | None = None
_dense_checked = False


def get_lexical() -> LexicalEncoder:
    global _lexical
    if _lexical is None:
        _lexical = LexicalEncoder()
    return _lexical


def get_dense() -> SentenceTransformerEmbeddings | None:
    """sentence-transformers si EMBEDDING_BACKEND le permet et que le paquet est installé, sinon None."""
    global _dense, _dense_checked
    if _dense_checked:
        return _dense
    _dense_checked = True
    backend = settings.embedding_backend
    if backend in ("auto", "sentence-transformers"):
        try:
            _dense = SentenceTransformerEmbeddings(settings.embedding_model)
            log.info("Embeddings denses : %s", settings.embedding_model)
        except Exception as exc:
            if backend == "sentence-transformers":
                raise
            log.warning("sentence-transformers indisponible (%s) : recherche lexicale seule (BM25 + caractères)", exc)
    return _dense


def describe() -> str:
    return "hybrid: BM25 + char TF-IDF" + (" + dense multilingual" if get_dense() else "")
