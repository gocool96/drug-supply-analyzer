"""Build the searchable index: doc_recall -> chunks -> vectors -> rag_chunk."""

from __future__ import annotations

import logging
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

import config
from src.rag.chunking import chunk_text
from src.rag.embeddings import EmbeddingBackend, get_backend
from src.rag.store import upsert_chunks

LOGGER = logging.getLogger(__name__)


def _existing_chunk_texts(
    conn: sqlite3.Connection, backend: str
) -> Dict[str, List[str]]:
    """Chunk text already stored for this backend, keyed by recall_id."""
    rows = conn.execute(
        """
        SELECT recall_id, chunk_index, text
        FROM rag_chunk
        WHERE backend = ?
        ORDER BY recall_id, chunk_index
        """,
        (backend,),
    ).fetchall()

    existing: Dict[str, List[str]] = {}
    for recall_id, _chunk_index, text in rows:
        existing.setdefault(recall_id, []).append(text)
    return existing


def build_index(
    conn: sqlite3.Connection,
    rebuild: bool = False,
    backend: Optional[EmbeddingBackend] = None,
) -> Dict[str, Any]:
    """Chunk and embed every recall notice, writing the result to rag_chunk.

    Idempotent: the UNIQUE(recall_id, chunk_index) constraint makes re-inserting
    an update, and documents whose chunks are unchanged are skipped without
    re-encoding. `rebuild=True` clears the table and refits the backend, which
    is the only correct way to change chunk size or embedding backend -- vectors
    from two different fits are not comparable.
    """
    backend = backend or get_backend()

    documents: List[Tuple[str, str]] = conn.execute(
        "SELECT recall_id, full_text FROM doc_recall ORDER BY recall_id"
    ).fetchall()

    if rebuild:
        conn.execute("DELETE FROM rag_chunk")

    doc_chunks: List[Tuple[str, List[str]]] = []
    for recall_id, full_text in documents:
        chunks = chunk_text(full_text or "")
        if chunks:
            doc_chunks.append((recall_id, chunks))

    corpus = [chunk for _, chunks in doc_chunks for chunk in chunks]

    stats: Dict[str, Any] = {
        "backend": backend.name,
        "dim": None,
        "documents": len(documents),
        "documents_indexed": 0,
        "documents_skipped": 0,
        "chunks_written": 0,
        "chunks_skipped": 0,
        "chunks_total": 0,
    }

    if not corpus:
        conn.commit()
        LOGGER.info("No recall text to index.")
        return stats

    # Fit before encoding anything: with TF-IDF the vocabulary must come from
    # the whole corpus, not from whichever document happens to be first.
    backend.fit(corpus, force=rebuild)
    stats["dim"] = backend.dim

    existing = {} if rebuild else _existing_chunk_texts(conn, backend.name)

    for recall_id, chunks in doc_chunks:
        if existing.get(recall_id) == chunks:
            stats["documents_skipped"] += 1
            stats["chunks_skipped"] += len(chunks)
            continue

        vectors = backend.encode(chunks)
        upsert_chunks(conn, recall_id, chunks, vectors, backend.name)
        stats["documents_indexed"] += 1
        stats["chunks_written"] += len(chunks)

    conn.commit()

    stats["chunks_total"] = int(
        conn.execute(
            "SELECT COUNT(*) FROM rag_chunk WHERE backend = ?", (backend.name,)
        ).fetchone()[0]
    )

    LOGGER.info(
        "Index ready: %d chunks from %d documents via %s (dim=%d); "
        "%d chunks written, %d unchanged.",
        stats["chunks_total"],
        stats["documents"],
        stats["backend"],
        stats["dim"],
        stats["chunks_written"],
        stats["chunks_skipped"],
    )
    return stats


def index_stats(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Quick summary of what is currently indexed, for the UI and the CLI."""
    rows = conn.execute(
        """
        SELECT backend, COUNT(*), COUNT(DISTINCT recall_id), MAX(embedding_dim)
        FROM rag_chunk
        GROUP BY backend
        """
    ).fetchall()
    return {
        "documents": int(
            conn.execute("SELECT COUNT(*) FROM doc_recall").fetchone()[0]
        ),
        "by_backend": [
            {
                "backend": backend,
                "chunks": int(chunks),
                "documents": int(docs),
                "dim": int(dim) if dim is not None else None,
            }
            for backend, chunks, docs, dim in rows
        ],
        "chunk_size": config.CHUNK_SIZE_CHARS,
        "chunk_overlap": config.CHUNK_OVERLAP_CHARS,
    }
