from __future__ import annotations

import re

from .config import CHUNK_CHARS, CHUNK_OVERLAP

_PARA_SPLIT = re.compile(r"\n\s*\n")


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Simple paragraph-aware windowing. Good enough for the spike — swap for semantic
    splitting later if retrieval quality demands it."""
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    paras = [p.strip() for p in _PARA_SPLIT.split(text) if p.strip()]
    chunks: list[str] = []
    buf = ""
    for p in paras:
        if len(buf) + len(p) + 2 <= size:
            buf = f"{buf}\n\n{p}" if buf else p
            continue
        if buf:
            chunks.append(buf)
        if len(p) <= size:
            buf = p
            continue
        # paragraph larger than window — slide over it
        i = 0
        while i < len(p):
            chunks.append(p[i : i + size])
            i += max(size - overlap, 1)
        buf = ""
    if buf:
        chunks.append(buf)
    return chunks
