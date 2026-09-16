"""Question answering over the indexed recall notices.

Two steps, and they are worth keeping separate:

  retrieve()  finds the passages most similar to the question.
  answer()    asks a model to write prose using ONLY those passages.

The second step is what "grounded" means. A model asked a question cold will
produce a fluent, plausible, occasionally invented answer, because it is
predicting text rather than looking anything up. Handing it the actual source
passages and forbidding outside knowledge turns the task from recall into
reading comprehension, which is a far easier thing to get right -- and it lets
the user check every claim against the passage it came from.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Any, Dict, List, Optional

import config
from src.rag.embeddings import EmbeddingBackend, get_backend
from src.rag.store import cosine_search, load_index

LOGGER = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are a careful analyst answering questions about Government of Canada health product recall notices (drugs and medical devices).

Rules:
1. Answer ONLY from the passages supplied in the user message. They are your only source. Do not use outside knowledge about these products, companies, or recalls.
2. Cite the recall you used for each claim, by title and recall id, like: (RA-12345 "Brand X oral solution").
3. If the passages do not contain the answer, say exactly that -- "The retrieved recall notices do not contain that information." -- and stop. Do not guess, do not extrapolate, and do not fill the gap from memory.
4. Prefer specifics from the text (product names, companies, lot numbers, dates, hazards) over generalities.
5. Be brief. A few sentences is usually enough.

Rule 3 matters more than rule 1: an honest "not in the sources" is a correct answer, while a confident invented one is the failure mode this whole system exists to prevent."""


def _format_passages(passages: List[Dict[str, Any]]) -> str:
    blocks = []
    for i, passage in enumerate(passages, start=1):
        blocks.append(
            "[{n}] recall_id: {rid}\n"
            "    title: {title}\n"
            "    url: {url}\n"
            "    text: {text}".format(
                n=i,
                rid=passage.get("recall_id"),
                title=passage.get("title"),
                url=passage.get("url") or "(none)",
                text=passage.get("text", "").strip(),
            )
        )
    return "\n\n".join(blocks)


def build_user_content(question: str, passages: List[Dict[str, Any]]) -> str:
    """The user turn: the passages first, then the question they must answer."""
    return (
        "Retrieved passages from Health Canada recall notices:\n\n"
        f"{_format_passages(passages)}\n\n"
        "---\n"
        f"Question: {question.strip()}\n\n"
        "Answer using only the passages above, citing the recall id and title."
    )


def retrieve(
    conn: sqlite3.Connection,
    question: str,
    top_k: int = config.RETRIEVAL_TOP_K,
    backend: Optional[EmbeddingBackend] = None,
) -> List[Dict[str, Any]]:
    """Return the top_k most similar chunks, best first."""
    if not question or not question.strip():
        return []

    backend = backend or get_backend()
    ids, matrix, metadata = load_index(conn, backend=backend.name)
    if not ids:
        return []

    try:
        dim = backend.dim
    except RuntimeError as exc:
        # TF-IDF vectorizer missing while vectors exist: encoding the question
        # now would put it in a different space from the index. Fail loudly.
        raise RuntimeError(
            "The index was built with a fitted TF-IDF vectorizer that is no "
            "longer on disk. Run build_index(conn, rebuild=True)."
        ) from exc

    if matrix.shape[1] != dim:
        raise RuntimeError(
            f"Index dimension {matrix.shape[1]} does not match the backend's "
            f"{dim}. Run build_index(conn, rebuild=True)."
        )

    query_vec = backend.encode([question])[0]
    hits = cosine_search(query_vec, matrix, top_k)

    passages: List[Dict[str, Any]] = []
    for row_index, score in hits:
        passage = dict(metadata[row_index])
        passage["score"] = score
        passages.append(passage)
    return passages


def answer(
    conn: sqlite3.Connection,
    question: str,
    top_k: int = config.RETRIEVAL_TOP_K,
    backend: Optional[EmbeddingBackend] = None,
    client: Optional[Any] = None,
) -> Dict[str, Any]:
    """Retrieve passages and, if possible, write a grounded answer over them.

    Always returns the same shape: answer, passages, model, grounded, error.
    """
    passages = retrieve(conn, question, top_k=top_k, backend=backend)
    result: Dict[str, Any] = {
        "answer": None,
        "passages": passages,
        "model": None,
        "grounded": False,
        "error": None,
    }

    if not passages:
        result["error"] = "no_passages"
        return result

    # No API key is a supported mode, not an error. Retrieval is the half of RAG
    # that costs nothing and needs no account, and the passages are already the
    # citable evidence -- so without credentials the app degrades to a semantic
    # search over recall notices rather than refusing to run.
    if client is None and not config.has_anthropic_credentials():
        result["error"] = "no_credentials"
        return result

    try:
        import anthropic
    except ImportError:
        LOGGER.info("The anthropic package is not installed; returning passages only.")
        result["error"] = "sdk_missing"
        return result

    if client is None:
        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment

    try:
        response = client.messages.create(
            model=config.ANTHROPIC_MODEL,
            max_tokens=config.ANSWER_MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": build_user_content(question, passages)}],
        )
    # Most specific first: a bad model name is permanent, a rate limit is worth
    # retrying, a connection error never reached the API at all.
    except anthropic.NotFoundError:
        LOGGER.warning("Model %r not found for this account.", config.ANTHROPIC_MODEL)
        result["error"] = "model_not_found"
        return result
    except anthropic.RateLimitError:
        LOGGER.warning("Anthropic rate limit hit; returning passages only.")
        result["error"] = "rate_limited"
        return result
    except anthropic.APIStatusError as exc:
        LOGGER.warning("Anthropic API returned status %s.", exc.status_code)
        result["error"] = f"api_status_{exc.status_code}"
        return result
    except anthropic.APIConnectionError:
        LOGGER.warning("Could not reach the Anthropic API; returning passages only.")
        result["error"] = "connection_error"
        return result

    # response.content is a list of blocks and not every block is text, so read
    # .text only after checking the type rather than assuming content[0].
    text_parts = [block.text for block in response.content if block.type == "text"]
    text = "".join(text_parts).strip()

    if not text:
        result["error"] = "empty_response"
        return result

    result["answer"] = text
    result["model"] = config.ANTHROPIC_MODEL
    result["grounded"] = True
    return result
