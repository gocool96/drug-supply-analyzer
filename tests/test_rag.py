"""Tests for the RAG layer.

No network and no Anthropic API calls: the embedding backend under test is
TF-IDF (pure scikit-learn), and the one test that exercises the LLM path passes
in a fake client.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.rag import qa  # noqa: E402
from src.rag.chunking import chunk_text  # noqa: E402
from src.rag.embeddings import TfidfBackend  # noqa: E402
from src.rag.index import build_index  # noqa: E402
from src.rag.store import (  # noqa: E402
    blob_to_vector,
    cosine_search,
    load_index,
    upsert_chunks,
    vector_to_blob,
)


# --- fixtures --------------------------------------------------------------

FIXTURE_RECALLS = [
    (
        "RA-0001",
        "Acme Pharma recalls Cardiozol tablets",
        "https://example.invalid/ra-0001",
        (
            "Acme Pharma is recalling three lots of Cardiozol 40 mg tablets. "
            "Testing found the tablets contain more active ingredient than the "
            "label states. Taking too much of this blood pressure medicine may "
            "cause fainting. The affected lot numbers are 4471B, 4472B and 4473B. "
            "Consumers should stop taking the product and return it to a pharmacy."
        ),
    ),
    (
        "RA-0002",
        "Northern Devices infusion pump software defect",
        "https://example.invalid/ra-0002",
        (
            "Northern Devices has identified a software defect in the Model 7 "
            "infusion pump. Under rare conditions the pump may deliver an "
            "incorrect dose to the patient. Hospitals should apply the firmware "
            "update supplied by the manufacturer before further clinical use. "
            "No injuries have been reported to date."
        ),
    ),
    (
        "RA-0003",
        "Unauthorized weight loss capsules seized",
        "https://example.invalid/ra-0003",
        (
            "Health Canada seized unauthorized weight loss capsules sold online. "
            "Laboratory analysis detected sibutramine, a prescription substance "
            "removed from the Canadian market. Sibutramine raises blood pressure "
            "and heart rate and may increase the risk of stroke. Consumers should "
            "stop using the capsules immediately and consult a health professional."
        ),
    ),
]


@pytest.fixture()
def conn(tmp_path):
    """A temp SQLite database created from the real schema, with fixture docs."""
    connection = sqlite3.connect(tmp_path / "test.db")
    connection.executescript(config.SCHEMA_PATH.read_text(encoding="utf-8"))
    connection.executemany(
        """
        INSERT INTO doc_recall
            (recall_id, title, url, category, start_date, date_published, full_text, fetched_at)
        VALUES (?, ?, ?, '3', '2026-01-01', '2026-01-02', ?, '2026-01-03T00:00:00Z')
        """,
        FIXTURE_RECALLS,
    )
    connection.commit()
    yield connection
    connection.close()


@pytest.fixture()
def backend(tmp_path):
    """TF-IDF backend persisted inside the temp dir, never into data/."""
    return TfidfBackend(model_path=tmp_path / "tfidf_vectorizer.joblib")


# --- chunking --------------------------------------------------------------


def test_chunk_overlap_carries_text_across_the_boundary():
    sentence = "Lot 4471B of the tablets was recalled by the manufacturer. "
    text = sentence * 60  # ~3400 characters, several chunks

    chunks = chunk_text(text, size=500, overlap=120)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 500
    # The tail of each chunk must reappear in the next one, which is the whole
    # point of overlap: a fact straddling the cut still survives intact somewhere.
    for current, following in zip(chunks, chunks[1:]):
        assert current[-40:] in following


def test_chunk_text_shorter_than_one_chunk_is_returned_whole():
    text = "A short recall notice about one product."
    assert chunk_text(text, size=500, overlap=100) == [text]


def test_chunk_text_handles_empty_and_whitespace_only_text():
    assert chunk_text("", size=500, overlap=100) == []
    assert chunk_text("   \n\t  ", size=500, overlap=100) == []


def test_chunk_text_without_sentence_punctuation():
    text = " ".join(["capsule"] * 400)  # no . ! or ? anywhere

    chunks = chunk_text(text, size=300, overlap=50)

    assert len(chunks) > 1
    assert all(chunk.strip() for chunk in chunks)
    assert all(len(chunk) <= 300 for chunk in chunks)
    # Falls back to a whitespace boundary, so no word is cut in half.
    assert all(not chunk.endswith("caps") for chunk in chunks)


def test_chunk_text_with_no_whitespace_at_all_still_terminates():
    chunks = chunk_text("x" * 1000, size=200, overlap=50)

    assert len(chunks) > 1
    assert "".join(chunk[0] for chunk in chunks)  # non-empty chunks
    assert all(len(chunk) <= 200 for chunk in chunks)


# --- cosine similarity -----------------------------------------------------


def test_cosine_search_ranks_the_closest_vector_first():
    # Row 1 points the same way as the query, row 0 is orthogonal to it, and
    # row 2 is 45 degrees away. Expected order by inspection: 1, 2, 0.
    matrix = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    query = np.array([2.0, 0.0, 0.0], dtype=np.float32)  # magnitude is ignored

    results = cosine_search(query, matrix, top_k=3)

    assert [row for row, _ in results] == [1, 2, 0]
    assert results[0][1] == pytest.approx(1.0, abs=1e-6)
    assert results[1][1] == pytest.approx(0.70710678, abs=1e-6)
    assert results[2][1] == pytest.approx(0.0, abs=1e-6)


def test_cosine_search_survives_zero_norm_vectors():
    matrix = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    query = np.array([1.0, 0.0], dtype=np.float32)

    results = cosine_search(query, matrix, top_k=2)

    assert results[0] == (1, pytest.approx(1.0, abs=1e-6))
    assert results[1][1] == pytest.approx(0.0)  # no NaN from dividing by zero
    # A zero-length query has no direction, so nothing can be ranked against it.
    assert cosine_search(np.zeros(2, dtype=np.float32), matrix, top_k=2) == []


def test_cosine_search_top_k_limits_and_empty_matrix():
    matrix = np.eye(4, dtype=np.float32)
    assert len(cosine_search(matrix[0], matrix, top_k=2)) == 2
    assert cosine_search(matrix[0], np.zeros((0, 0), dtype=np.float32), top_k=3) == []


# --- storage ---------------------------------------------------------------


def test_float32_blob_round_trips_through_sqlite(conn):
    vectors = np.array(
        [[0.1, -2.5, 3.75, 1e-7], [0.0, 1.0, -1.0, 12345.678]], dtype=np.float32
    )

    upsert_chunks(conn, "RA-0001", ["first chunk", "second chunk"], vectors, "tfidf")
    conn.commit()

    rows = conn.execute(
        "SELECT embedding, embedding_dim FROM rag_chunk ORDER BY chunk_index"
    ).fetchall()

    assert len(rows) == 2
    restored = np.vstack([blob_to_vector(blob, dim) for blob, dim in rows])
    # float32 in, float32 out -- the bytes are the array, so this is exact.
    np.testing.assert_array_equal(restored, vectors)


def test_vector_to_blob_is_four_bytes_per_dimension():
    blob = vector_to_blob(np.array([1.0, 2.0, 3.0], dtype=np.float32))
    assert len(blob) == 3 * 4


def test_upsert_removes_chunks_that_no_longer_exist(conn):
    upsert_chunks(conn, "RA-0001", ["a", "b", "c"], np.eye(3, dtype=np.float32), "tfidf")
    upsert_chunks(conn, "RA-0001", ["a", "b"], np.eye(2, dtype=np.float32), "tfidf")
    conn.commit()

    assert conn.execute("SELECT COUNT(*) FROM rag_chunk").fetchone()[0] == 2


def test_load_index_returns_aligned_ids_matrix_and_metadata(conn, backend):
    build_index(conn, backend=backend)

    ids, matrix, metadata = load_index(conn, backend="tfidf")

    assert len(ids) == matrix.shape[0] == len(metadata)
    assert matrix.dtype == np.float32
    assert matrix.shape[1] == backend.dim
    assert {m["recall_id"] for m in metadata} == {"RA-0001", "RA-0002", "RA-0003"}
    assert all(m["title"] for m in metadata)  # joined from doc_recall


# --- indexing --------------------------------------------------------------


def test_build_index_is_idempotent(conn, backend):
    first = build_index(conn, backend=backend)
    count_after_first = conn.execute("SELECT COUNT(*) FROM rag_chunk").fetchone()[0]

    second = build_index(conn, backend=backend)
    count_after_second = conn.execute("SELECT COUNT(*) FROM rag_chunk").fetchone()[0]

    assert count_after_first > 0
    assert count_after_second == count_after_first
    assert first["chunks_written"] == count_after_first
    assert second["chunks_written"] == 0  # nothing changed, so nothing re-encoded
    assert second["chunks_skipped"] == count_after_first


def test_build_index_rebuild_refits_and_keeps_the_index_consistent(conn, tmp_path):
    backend = TfidfBackend(model_path=tmp_path / "v.joblib")
    build_index(conn, backend=backend)
    before = conn.execute("SELECT COUNT(*) FROM rag_chunk").fetchone()[0]

    stats = build_index(conn, rebuild=True, backend=backend)

    assert stats["chunks_written"] == before
    _, matrix, _ = load_index(conn, backend="tfidf")
    assert matrix.shape[1] == backend.dim


def test_tfidf_vectorizer_is_persisted_so_query_time_uses_the_same_space(
    conn, tmp_path
):
    vectorizer_path = tmp_path / "tfidf_vectorizer.joblib"
    build_index(conn, backend=TfidfBackend(model_path=vectorizer_path))

    assert vectorizer_path.exists()

    # A brand new backend object, as a separate query-time process would have.
    reloaded = TfidfBackend(model_path=vectorizer_path)
    assert reloaded.is_fitted
    _, matrix, _ = load_index(conn, backend="tfidf")
    assert reloaded.dim == matrix.shape[1]


def test_retrieve_finds_the_relevant_recall(conn, backend):
    build_index(conn, backend=backend)

    passages = qa.retrieve(conn, "sibutramine weight loss capsules", top_k=3, backend=backend)

    assert passages
    assert passages[0]["recall_id"] == "RA-0003"
    assert passages[0]["score"] > 0
    # Scores come back sorted best-first.
    assert [p["score"] for p in passages] == sorted(
        [p["score"] for p in passages], reverse=True
    )


# --- answering -------------------------------------------------------------


def test_answer_without_credentials_still_returns_passages(
    conn, backend, monkeypatch
):
    build_index(conn, backend=backend)
    monkeypatch.setattr(config, "has_anthropic_credentials", lambda: False)

    result = qa.answer(conn, "Why were the infusion pumps recalled?", backend=backend)

    assert result["grounded"] is False
    assert result["answer"] is None
    assert result["model"] is None
    assert result["error"] == "no_credentials"
    assert len(result["passages"]) > 0
    assert all("text" in p and "recall_id" in p for p in result["passages"])


class _Block:
    def __init__(self, type_: str, text: str = "") -> None:
        self.type = type_
        self.text = text


class _FakeResponse:
    def __init__(self, blocks):
        self.content = blocks


class _FakeMessages:
    def __init__(self, response):
        self._response = response
        self.captured = {}

    def create(self, **kwargs):
        self.captured = kwargs
        return self._response


class _FakeClient:
    """Stands in for anthropic.Anthropic -- no network, no key."""

    def __init__(self, blocks):
        self.messages = _FakeMessages(_FakeResponse(blocks))


def test_answer_with_mocked_client_reads_only_text_blocks(conn, backend):
    build_index(conn, backend=backend)
    client = _FakeClient(
        [
            _Block("tool_use"),  # a non-text block must be skipped, not crashed on
            _Block("text", "The Model 7 pump had a software defect (RA-0002)."),
        ]
    )

    result = qa.answer(
        conn, "infusion pump software defect", backend=backend, client=client
    )

    assert result["grounded"] is True
    assert result["answer"] == "The Model 7 pump had a software defect (RA-0002)."
    assert result["model"] == config.ANTHROPIC_MODEL
    assert result["error"] is None

    sent = client.messages.captured
    assert sent["model"] == config.ANTHROPIC_MODEL
    assert sent["max_tokens"] == config.ANSWER_MAX_TOKENS
    assert "only from the passages" in sent["system"].lower()
    assert sent["messages"][0]["role"] == "user"
    assert "RA-0002" in sent["messages"][0]["content"]
    # No thinking/prefill parameters -- those error on current models.
    assert "thinking" not in sent
    assert len(sent["messages"]) == 1


def test_answer_degrades_to_passages_when_the_api_fails(conn, backend):
    import anthropic

    try:  # the SDK moved from httpx to httpx2; the tests follow whichever is here
        import httpx2 as httpx
    except ImportError:  # pragma: no cover
        import httpx

    class _FailingMessages:
        def create(self, **kwargs):
            raise anthropic.RateLimitError(
                "slow down",
                response=httpx.Response(
                    429, request=httpx.Request("POST", "https://api.invalid/v1/messages")
                ),
                body=None,
            )

    class _FailingClient:
        messages = _FailingMessages()

    build_index(conn, backend=backend)

    result = qa.answer(
        conn, "Cardiozol tablets lot numbers", backend=backend, client=_FailingClient()
    )

    assert result["grounded"] is False
    assert result["answer"] is None
    assert result["error"] == "rate_limited"
    assert len(result["passages"]) > 0  # the UI still has something to show


def test_answer_on_an_empty_index_returns_no_passages(conn, backend):
    result = qa.answer(conn, "anything at all", backend=backend)

    assert result["passages"] == []
    assert result["grounded"] is False
    assert result["error"] == "no_passages"
