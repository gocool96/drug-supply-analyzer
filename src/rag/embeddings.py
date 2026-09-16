"""Turn text into vectors.

An embedding is a fixed-length list of numbers positioned so that texts with
similar meaning end up close together. Two backends are supported:

  sentence-transformers -- a small pretrained neural model. Understands that
      "heart pump" and "cardiac device" are related even with no shared words.
  tfidf -- classic bag-of-words weighting fitted on this corpus. Purely lexical,
      but has no heavy dependencies.

The fallback is deliberate: sentence-transformers pulls in torch (~2 GB), so
insisting on it would mean nobody can clone this repo and run it in a minute.
'auto' takes the better model when it happens to be installed and quietly uses
TF-IDF otherwise.
"""

from __future__ import annotations

import abc
import logging
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np

import config

LOGGER = logging.getLogger(__name__)

SENTENCE_TRANSFORMERS = "sentence-transformers"
TFIDF = "tfidf"


class EmbeddingBackend(abc.ABC):
    """Common interface so index-time and query-time code never branch."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Short identifier, also written to rag_chunk.backend."""

    @property
    @abc.abstractmethod
    def dim(self) -> int:
        """Length of one embedding vector."""

    def fit(self, corpus: Sequence[str], force: bool = False) -> None:
        """Learn whatever the backend needs from the corpus. Default: nothing."""
        return None

    @abc.abstractmethod
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return an (len(texts), dim) float32 array."""


class SentenceTransformerBackend(EmbeddingBackend):
    """Pretrained transformer embeddings. Requires the optional package."""

    def __init__(self, model_name: str = config.SENTENCE_TRANSFORMER_MODEL) -> None:
        from sentence_transformers import SentenceTransformer  # local: optional dep

        self._model_name = model_name
        self._model = SentenceTransformer(model_name)
        self._dim = int(self._model.get_sentence_embedding_dimension())

    @property
    def name(self) -> str:
        return SENTENCE_TRANSFORMERS

    @property
    def dim(self) -> int:
        return self._dim

    # fit() is inherited as a no-op on purpose: the model weights are pretrained
    # and frozen, so index-time and query-time vectors are in the same space by
    # construction. Only TF-IDF has a fit/persist problem to solve.

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        vectors = self._model.encode(
            texts, convert_to_numpy=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)


class TfidfBackend(EmbeddingBackend):
    """TF-IDF vectors, fitted on this corpus and persisted to disk.

    THE trap in this module: a TfidfVectorizer's output space is defined by the
    vocabulary it was fitted on. Fit it again on different text (or forget to
    fit it at all at query time) and column 12 no longer means the same word --
    the query vector lands in a different space from the stored ones and cosine
    similarity returns noise, silently.

    The fix is to fit exactly once, persist the fitted vectorizer next to the
    database with joblib, and reload that same object at query time. Rebuilding
    the index refits it and rewrites every stored vector together, so the two
    can never drift apart.
    """

    DEFAULT_VECTORIZER_PATH = config.DATA_DIR / "tfidf_vectorizer.joblib"

    def __init__(self, model_path: Optional[Union[str, Path]] = None) -> None:
        self.model_path = Path(model_path) if model_path else self.DEFAULT_VECTORIZER_PATH
        self._vectorizer = None
        self._load()

    @property
    def name(self) -> str:
        return TFIDF

    @property
    def is_fitted(self) -> bool:
        return self._vectorizer is not None

    @property
    def dim(self) -> int:
        self._require_fitted()
        return len(self._vectorizer.vocabulary_)

    def _require_fitted(self) -> None:
        if self._vectorizer is None:
            raise RuntimeError(
                "TF-IDF vectorizer is not fitted. Run build_index() first -- it "
                f"fits the vectorizer and saves it to {self.model_path}."
            )

    def _load(self) -> None:
        if not self.model_path.exists():
            return
        try:
            import joblib

            self._vectorizer = joblib.load(self.model_path)
            LOGGER.info("Loaded fitted TF-IDF vectorizer from %s", self.model_path)
        except Exception as exc:  # corrupt or written by an incompatible version
            LOGGER.warning("Could not load %s (%s); will refit.", self.model_path, exc)
            self._vectorizer = None

    def fit(self, corpus: Sequence[str], force: bool = False) -> None:
        if self.is_fitted and not force:
            return

        import joblib
        from sklearn.feature_extraction.text import TfidfVectorizer

        corpus = [t for t in corpus if t and t.strip()]
        if not corpus:
            raise ValueError("Cannot fit TF-IDF on an empty corpus.")

        vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            # Bigrams catch phrases that matter here -- "medical device",
            # "lot number" -- which unigrams alone would scatter.
            ngram_range=(1, 2),
            min_df=1,
            max_features=20000,
            sublinear_tf=True,
        )
        vectorizer.fit(corpus)
        if not vectorizer.vocabulary_:
            raise ValueError("TF-IDF produced an empty vocabulary from this corpus.")

        self._vectorizer = vectorizer
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(vectorizer, self.model_path)
        LOGGER.info(
            "Fitted TF-IDF on %d chunks (dim=%d) and saved to %s",
            len(corpus),
            len(vectorizer.vocabulary_),
            self.model_path,
        )

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        self._require_fitted()
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        # transform(), never fit_transform() -- see the class docstring.
        matrix = self._vectorizer.transform(texts)
        return np.asarray(matrix.toarray(), dtype=np.float32)


def get_backend(
    name: str = config.EMBEDDING_BACKEND,
    tfidf_model_path: Optional[Union[str, Path]] = None,
) -> EmbeddingBackend:
    """Build a backend by name. 'auto' prefers sentence-transformers."""
    name = (name or "auto").strip().lower()

    if name in (SENTENCE_TRANSFORMERS, "st", "sbert"):
        return SentenceTransformerBackend()

    if name == TFIDF:
        return TfidfBackend(model_path=tfidf_model_path)

    if name != "auto":
        LOGGER.warning("Unknown embedding backend %r; treating it as 'auto'.", name)

    try:
        backend = SentenceTransformerBackend()
        LOGGER.info("Embedding backend: sentence-transformers (%s)", config.SENTENCE_TRANSFORMER_MODEL)
        return backend
    except Exception as exc:
        # ImportError when the package is absent, but also OSError/HTTPError when
        # the model weights cannot be downloaded. Neither should stop the app.
        LOGGER.info("sentence-transformers unavailable (%s); using TF-IDF.", exc)
        return TfidfBackend(model_path=tfidf_model_path)


def available_backends() -> List[str]:
    """Which backends this environment can actually construct."""
    names = [TFIDF]
    try:
        import sentence_transformers  # noqa: F401

        names.insert(0, SENTENCE_TRANSFORMERS)
    except ImportError:
        pass
    return names
