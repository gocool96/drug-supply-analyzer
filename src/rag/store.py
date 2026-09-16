"""Persist chunk vectors in SQLite and search them.

There is no vector database here on purpose. A few thousand chunks fit in a
numpy array of a few megabytes, and one matrix-vector product ranks all of them
in under a millisecond. Keeping the vectors in the same SQLite file as the
analytics tables also means retrieval can be pre-filtered by structured columns
(date, category) before any similarity maths happens.
"""

from __future__ import annotations

import sqlite3
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

Metadata = Dict[str, Any]


def vector_to_blob(vector: np.ndarray) -> bytes:
    """float32 buffer -- 4 bytes per dimension, no serialisation overhead."""
    return np.asarray(vector, dtype=np.float32).ravel().tobytes()


def blob_to_vector(blob: bytes, dim: int) -> np.ndarray:
    """Inverse of vector_to_blob. The stored embedding_dim gives the shape."""
    vector = np.frombuffer(blob, dtype=np.float32)
    if vector.size != dim:
        raise ValueError(f"Expected {dim} floats in blob, found {vector.size}.")
    return vector


def upsert_chunks(
    conn: sqlite3.Connection,
    recall_id: str,
    chunks: Sequence[str],
    vectors: np.ndarray,
    backend: str,
) -> int:
    """Write one document's chunks. Safe to call repeatedly for the same doc."""
    chunks = list(chunks)
    vectors = np.asarray(vectors, dtype=np.float32)

    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise ValueError(
            f"Expected {len(chunks)} vectors, got array of shape {vectors.shape}."
        )

    dim = int(vectors.shape[1]) if chunks else 0
    rows = [
        (recall_id, i, chunk, vector_to_blob(vectors[i]), dim, backend)
        for i, chunk in enumerate(chunks)
    ]

    # UNIQUE(recall_id, chunk_index) turns this into an update on re-runs, which
    # is what makes build_index idempotent instead of duplicating every chunk.
    conn.executemany(
        """
        INSERT INTO rag_chunk (recall_id, chunk_index, text, embedding, embedding_dim, backend)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(recall_id, chunk_index) DO UPDATE SET
            text          = excluded.text,
            embedding     = excluded.embedding,
            embedding_dim = excluded.embedding_dim,
            backend       = excluded.backend
        """,
        rows,
    )

    # If the document got shorter, drop the chunks that no longer exist.
    conn.execute(
        "DELETE FROM rag_chunk WHERE recall_id = ? AND chunk_index >= ?",
        (recall_id, len(chunks)),
    )
    return len(chunks)


def load_index(
    conn: sqlite3.Connection, backend: Optional[str] = None
) -> Tuple[List[int], np.ndarray, List[Metadata]]:
    """Load every stored vector into one (n_chunks, dim) float32 matrix.

    Returns (chunk_ids, matrix, metadata); the three are aligned by row index.
    Filtering by backend matters: vectors from different backends are not
    comparable, so mixing them would produce meaningless scores.
    """
    sql = """
        SELECT c.chunk_id, c.recall_id, c.chunk_index, c.text,
               c.embedding, c.embedding_dim, d.title, d.url
        FROM rag_chunk c
        JOIN doc_recall d ON d.recall_id = c.recall_id
        WHERE c.embedding IS NOT NULL AND c.embedding_dim IS NOT NULL
    """
    params: Tuple[Any, ...] = ()
    if backend:
        sql += " AND c.backend = ?"
        params = (backend,)
    sql += " ORDER BY c.chunk_id"

    rows = conn.execute(sql, params).fetchall()
    if not rows:
        return [], np.zeros((0, 0), dtype=np.float32), []

    dim = int(rows[0][5])
    matrix = np.empty((len(rows), dim), dtype=np.float32)
    ids: List[int] = []
    metadata: List[Metadata] = []

    for row_index, row in enumerate(rows):
        chunk_id, rid, chunk_index, text, blob, row_dim, title, url = row
        if int(row_dim) != dim:
            raise ValueError(
                "rag_chunk holds vectors of mixed dimension "
                f"({dim} and {row_dim}). Rebuild the index."
            )
        matrix[row_index] = blob_to_vector(blob, dim)
        ids.append(int(chunk_id))
        metadata.append(
            {
                "chunk_id": int(chunk_id),
                "recall_id": rid,
                "chunk_index": int(chunk_index),
                "text": text,
                "title": title,
                "url": url,
            }
        )

    return ids, matrix, metadata


def cosine_search(
    query_vec: np.ndarray, matrix: np.ndarray, top_k: int
) -> List[Tuple[int, float]]:
    """Rank rows of `matrix` by cosine similarity to `query_vec`.

    Cosine similarity is the dot product of two vectors after both are scaled to
    unit length, so it measures the angle between them and ignores magnitude.
    That is what we want: a long chunk should not outrank a short one merely for
    having bigger numbers. 1.0 means the same direction, 0.0 means unrelated.

    Returns [(row_index, score), ...] sorted best-first.
    """
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.size == 0 or top_k <= 0:
        return []

    query = np.asarray(query_vec, dtype=np.float32).ravel()
    if query.shape[0] != matrix.shape[1]:
        raise ValueError(
            f"Query has {query.shape[0]} dimensions but the index has {matrix.shape[1]}."
        )

    query_norm = float(np.linalg.norm(query))
    if query_norm == 0.0:
        # A zero vector has no direction, so nothing is "similar" to it. With
        # TF-IDF this happens when the question shares no vocabulary at all.
        return []

    row_norms = np.linalg.norm(matrix, axis=1)
    safe_norms = np.where(row_norms == 0.0, 1.0, row_norms)  # avoid divide-by-zero
    scores = (matrix @ query) / (safe_norms * query_norm)
    scores = np.where(row_norms == 0.0, 0.0, scores)

    k = min(top_k, scores.shape[0])
    order = np.argsort(-scores, kind="stable")[:k]
    return [(int(i), float(scores[i])) for i in order]
