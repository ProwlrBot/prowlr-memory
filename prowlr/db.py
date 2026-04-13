from __future__ import annotations

import json
import sqlite3
import struct
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator

import sqlite_vec

from .config import DB_PATH, EMBED_DIM, ensure_dirs

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  id            INTEGER PRIMARY KEY,
  source        TEXT NOT NULL,
  source_key    TEXT NOT NULL,
  title         TEXT,
  target        TEXT,
  metadata      TEXT,
  mtime         REAL,
  ingested_at   REAL DEFAULT (strftime('%s','now')),
  UNIQUE(source, source_key)
);

CREATE TABLE IF NOT EXISTS chunks (
  id            INTEGER PRIMARY KEY,
  document_id   INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  ord           INTEGER NOT NULL,
  content       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);
"""


def _vec_schema(dim: int) -> str:
    return f"""
CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(
  chunk_id INTEGER PRIMARY KEY,
  embedding float[{dim}]
);
"""


def connect(path: Path = DB_PATH) -> sqlite3.Connection:
    ensure_dirs()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.executescript(_vec_schema(EMBED_DIM))
    conn.commit()


def pack_vector(vec) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec)


def upsert_document(
    conn: sqlite3.Connection,
    *,
    source: str,
    source_key: str,
    title: str | None,
    target: str | None,
    metadata: dict | None,
    mtime: float | None,
) -> tuple[int, bool]:
    """Return (document_id, is_new). If doc already exists with same mtime, is_new=False and caller should skip re-embedding."""
    row = conn.execute(
        "SELECT id, mtime FROM documents WHERE source = ? AND source_key = ?",
        (source, source_key),
    ).fetchone()
    meta_json = json.dumps(metadata) if metadata else None
    if row is None:
        cur = conn.execute(
            "INSERT INTO documents(source, source_key, title, target, metadata, mtime) VALUES (?,?,?,?,?,?)",
            (source, source_key, title, target, meta_json, mtime),
        )
        return int(cur.lastrowid), True
    doc_id, old_mtime = int(row[0]), row[1]
    if mtime is not None and old_mtime is not None and float(mtime) <= float(old_mtime):
        return doc_id, False
    conn.execute(
        "UPDATE documents SET title=?, target=?, metadata=?, mtime=? WHERE id=?",
        (title, target, meta_json, mtime, doc_id),
    )
    conn.execute("DELETE FROM chunks WHERE document_id=?", (doc_id,))
    conn.execute(
        "DELETE FROM vec_chunks WHERE chunk_id IN (SELECT id FROM chunks WHERE document_id=?)",
        (doc_id,),
    )
    return doc_id, True


def insert_chunks(
    conn: sqlite3.Connection,
    document_id: int,
    chunks_and_vecs: Iterable[tuple[str, list[float]]],
) -> int:
    n = 0
    for ord_idx, (content, vec) in enumerate(chunks_and_vecs):
        cur = conn.execute(
            "INSERT INTO chunks(document_id, ord, content) VALUES (?,?,?)",
            (document_id, ord_idx, content),
        )
        chunk_id = int(cur.lastrowid)
        conn.execute(
            "INSERT INTO vec_chunks(chunk_id, embedding) VALUES (?, ?)",
            (chunk_id, pack_vector(vec)),
        )
        n += 1
    return n


def stats(conn: sqlite3.Connection) -> dict:
    out: dict = {}
    out["documents_total"] = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    out["chunks_total"] = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    by_source = conn.execute(
        "SELECT source, COUNT(*) FROM documents GROUP BY source ORDER BY source"
    ).fetchall()
    out["by_source"] = {row[0]: row[1] for row in by_source}
    return out


@contextmanager
def session() -> Iterator[sqlite3.Connection]:
    conn = connect()
    init_db(conn)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()
