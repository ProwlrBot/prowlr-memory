"""Ingest hand-written bounty notes from ~/bounty/**/*.md.

Per-target layout is the recommended convention:
    ~/bounty/<program>/<target>/notes.md
    ~/bounty/<program>/<target>/findings.md

We extract program/target from the path when possible so Claude can filter recall
by target. Flat layouts still work — program/target will just be None.
"""

from __future__ import annotations

from pathlib import Path

from ..chunking import chunk_text
from ..config import BOUNTY_NOTES_DIR
from ..db import insert_chunks, upsert_document
from ..embed import embed_texts

SOURCE = "notes"


def _extract_target(rel: Path) -> tuple[str | None, str | None]:
    parts = rel.parts
    if len(parts) >= 3:
        return parts[0], parts[1]
    if len(parts) == 2:
        return parts[0], None
    return None, None


def discover_notes(notes_dir: Path = BOUNTY_NOTES_DIR) -> list[Path]:
    if not notes_dir.exists():
        return []
    return sorted(p for p in notes_dir.rglob("*.md") if p.is_file())


def ingest_notes(conn, notes_dir: Path = BOUNTY_NOTES_DIR) -> dict:
    files = discover_notes(notes_dir)
    processed = 0
    new_chunks = 0
    skipped = 0
    for path in files:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if not text.strip():
            skipped += 1
            continue
        rel = path.relative_to(notes_dir)
        program, target = _extract_target(rel)
        mtime = path.stat().st_mtime

        doc_id, is_new = upsert_document(
            conn,
            source=SOURCE,
            source_key=str(rel),
            title=path.stem,
            target=target,
            metadata={"program": program, "path": str(path)},
            mtime=mtime,
        )
        if not is_new:
            skipped += 1
            continue

        chunks = chunk_text(text)
        if not chunks:
            skipped += 1
            continue
        vecs = embed_texts(chunks)
        n = insert_chunks(conn, doc_id, zip(chunks, vecs))
        new_chunks += n
        processed += 1

    return {"files": len(files), "ingested": processed, "skipped": skipped, "chunks": new_chunks}
