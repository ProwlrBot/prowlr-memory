from __future__ import annotations

from functools import lru_cache
from typing import Iterable

from fastembed import TextEmbedding

from .config import EMBED_MODEL


@lru_cache(maxsize=1)
def _model() -> TextEmbedding:
    return TextEmbedding(model_name=EMBED_MODEL)


def embed_texts(texts: Iterable[str]) -> list[list[float]]:
    items = [t for t in texts if t and t.strip()]
    if not items:
        return []
    return [list(v) for v in _model().embed(items)]


def embed_query(text: str) -> list[float]:
    vecs = embed_texts([text])
    if not vecs:
        raise ValueError("empty query")
    return vecs[0]
