"""Split a document into overlapping text windows.

Why chunk at all: an embedding is one fixed-length vector per input, so the
longer the input the more its meaning gets averaged away. A whole recall notice
embedded as one vector matches everything weakly. Chunks keep each vector about
one topic, which is what makes retrieval sharp.
"""

from __future__ import annotations

import re
from typing import List

import config

# A sentence end is terminal punctuation, optionally followed by a closing
# quote or bracket, and then whitespace. The lookahead keeps the whitespace out
# of the match so the split index lands after the sentence, not inside it.
_SENTENCE_END = re.compile(r"[.!?][\"')\]]?(?=\s)")

_PARAGRAPH_BREAK = "\n\n"


def _find_split(text: str, start: int, end: int) -> int:
    """Return the best index in (start, end] to end a chunk at.

    Preference order: paragraph break, sentence end, any whitespace, hard cut.
    """
    # Only look in the second half of the window. Breaking earlier than that
    # would honour the boundary but produce chunks far below the target size.
    floor = start + (end - start) // 2
    window = text[floor:end]

    paragraph = window.rfind(_PARAGRAPH_BREAK)
    if paragraph != -1:
        return floor + paragraph + len(_PARAGRAPH_BREAK)

    last_sentence = None
    for match in _SENTENCE_END.finditer(window):
        last_sentence = match
    if last_sentence is not None:
        return floor + last_sentence.end() + 1  # +1 consumes the trailing space

    whitespace = max(window.rfind(" "), window.rfind("\n"), window.rfind("\t"))
    if whitespace != -1:
        return floor + whitespace + 1

    # No boundary anywhere -- e.g. one enormous unbroken token. Cut mid-word
    # rather than emitting a chunk larger than the caller asked for.
    return end


def chunk_text(
    text: str,
    size: int = config.CHUNK_SIZE_CHARS,
    overlap: int = config.CHUNK_OVERLAP_CHARS,
) -> List[str]:
    """Split `text` into chunks of at most `size` characters.

    Consecutive chunks share `overlap` characters. The overlap exists so that a
    fact spanning a chunk boundary ("...recalled because lot 4471B was" |
    "contaminated with...") still appears whole in at least one chunk, and can
    therefore still be retrieved.

    Returns [] for empty or whitespace-only text, and a single chunk for text
    that already fits.
    """
    if size <= 0:
        raise ValueError("size must be positive")

    if not text or not text.strip():
        return []

    text = text.strip()
    overlap = max(0, min(overlap, size - 1))

    if len(text) <= size:
        return [text]

    chunks: List[str] = []
    start = 0
    length = len(text)

    while start < length:
        end = start + size
        if end >= length:
            tail = text[start:].strip()
            if tail:
                chunks.append(tail)
            break

        split = _find_split(text, start, end)
        piece = text[start:split].strip()
        if piece:
            chunks.append(piece)

        next_start = split - overlap
        # A small window plus a large overlap could otherwise walk backwards and
        # loop forever, so never let the cursor fail to advance.
        if next_start <= start:
            next_start = split
        start = next_start

    return chunks
