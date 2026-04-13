from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from .db import pack_vector
from .embed import embed_query


@dataclass
class Hit:
    chunk_id: int
    document_id: int
    source: str
    source_key: str
    title: str | None
    target: str | None
    ord: int
    content: str
    distance: float


def recall(
    conn: sqlite3.Connection,
    query: str,
    *,
    k: int = 8,
    source: str | None = None,
    target: str | None = None,
) -> list[Hit]:
    qv = embed_query(query)
    # sqlite-vec KNN on the virtual table; join back to get metadata.
    sql = """
    SELECT c.id, c.document_id, d.source, d.source_key, d.title, d.target, c.ord, c.content, v.distance
    FROM vec_chunks v
    JOIN chunks    c ON c.id = v.chunk_id
    JOIN documents d ON d.id = c.document_id
    WHERE v.embedding MATCH ? AND k = ?
    """
    params: list = [pack_vector(qv), max(k * 4, k)]
    rows = conn.execute(sql + " ORDER BY v.distance", params).fetchall()
    out: list[Hit] = []
    for row in rows:
        hit = Hit(
            chunk_id=row[0],
            document_id=row[1],
            source=row[2],
            source_key=row[3],
            title=row[4],
            target=row[5],
            ord=row[6],
            content=row[7],
            distance=float(row[8]),
        )
        if source and hit.source != source:
            continue
        if target and (hit.target or "").lower() != target.lower():
            continue
        out.append(hit)
        if len(out) >= k:
            break
    return out
