"""Ingest public bug bounty program scopes from arkadiyt/bounty-targets-data.

Each platform (hackerone/bugcrowd/intigriti/yeswehack/federacy) has its own
JSON array of programs. We turn each program into a single document whose body
is a flattened "program card" summarizing scope, rewards, and policy links —
small enough for one-shot embedding, big enough for Claude to recall.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..chunking import chunk_text
from ..config import BOUNTY_TARGETS_DATA_DIR
from ..db import insert_chunks, upsert_document
from ..embed import embed_texts

SOURCE = "scopes"

_PLATFORMS = {
    "hackerone_data.json": "hackerone",
    "bugcrowd_data.json": "bugcrowd",
    "intigriti_data.json": "intigriti",
    "yeswehack_data.json": "yeswehack",
    "federacy_data.json": "federacy",
}


def _render_h1(prog: dict) -> tuple[str, str, str]:
    handle = prog.get("handle") or prog.get("name") or "unknown"
    name = prog.get("name") or handle
    url = prog.get("url") or ""
    website = prog.get("website") or ""
    offers_bounties = prog.get("offers_bounties")
    submission_state = prog.get("submission_state")
    targets = prog.get("targets") or {}
    in_scope = targets.get("in_scope") or []
    out_of_scope = targets.get("out_of_scope") or []

    lines = [
        f"# {name} (hackerone:{handle})",
        f"URL: {url}",
        f"Website: {website}",
        f"Bounties: {offers_bounties}  State: {submission_state}",
        "",
        "## In scope",
    ]
    for a in in_scope:
        ident = a.get("asset_identifier") or ""
        atype = a.get("asset_type") or ""
        elig = a.get("eligible_for_bounty")
        sev = a.get("max_severity") or ""
        lines.append(f"- [{atype}] {ident}  bounty={elig} severity={sev}")
    if out_of_scope:
        lines.append("")
        lines.append("## Out of scope")
        for a in out_of_scope:
            ident = a.get("asset_identifier") or ""
            atype = a.get("asset_type") or ""
            lines.append(f"- [{atype}] {ident}")
    return handle, name, "\n".join(lines)


def _render_bc(prog: dict) -> tuple[str, str, str]:
    name = prog.get("name") or "unknown"
    url = prog.get("url") or ""
    targets = prog.get("targets") or {}
    in_scope = targets.get("in_scope") or []
    out_of_scope = targets.get("out_of_scope") or []
    lines = [
        f"# {name} (bugcrowd)",
        f"URL: {url}",
        "",
        "## In scope",
    ]
    for a in in_scope:
        ident = a.get("target") or a.get("asset_identifier") or ""
        cat = a.get("category") or a.get("asset_type") or ""
        lines.append(f"- [{cat}] {ident}")
    if out_of_scope:
        lines.append("")
        lines.append("## Out of scope")
        for a in out_of_scope:
            ident = a.get("target") or a.get("asset_identifier") or ""
            cat = a.get("category") or a.get("asset_type") or ""
            lines.append(f"- [{cat}] {ident}")
    return url or name, name, "\n".join(lines)


def _render_generic(prog: dict, platform: str) -> tuple[str, str, str]:
    name = prog.get("name") or prog.get("handle") or "unknown"
    url = prog.get("url") or ""
    body = json.dumps(prog, indent=2, ensure_ascii=False)
    return url or name, name, f"# {name} ({platform})\nURL: {url}\n\n{body}"


_RENDERERS = {"hackerone": _render_h1, "bugcrowd": _render_bc}


def ingest_scopes(conn, data_dir: Path = BOUNTY_TARGETS_DATA_DIR) -> dict:
    if not data_dir.exists():
        return {"files": 0, "ingested": 0, "skipped": 0, "chunks": 0}

    processed = 0
    new_chunks = 0
    skipped = 0
    files_seen = 0

    for filename, platform in _PLATFORMS.items():
        path = data_dir / filename
        if not path.exists():
            continue
        files_seen += 1
        try:
            programs = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(programs, list):
            continue
        mtime = path.stat().st_mtime
        renderer = _RENDERERS.get(platform)

        batch_texts: list[str] = []
        batch_docs: list[int] = []

        for prog in programs:
            if not isinstance(prog, dict):
                continue
            if renderer is not None:
                key, title, body = renderer(prog)
            else:
                key, title, body = _render_generic(prog, platform)
            source_key = f"{platform}:{key}"
            doc_id, is_new = upsert_document(
                conn,
                source=SOURCE,
                source_key=source_key,
                title=title,
                target=None,
                metadata={"platform": platform, "handle": key},
                mtime=mtime,
            )
            if not is_new:
                skipped += 1
                continue
            chunks = chunk_text(body)
            if not chunks:
                skipped += 1
                continue
            # Batch across programs to amortize embedding overhead.
            for c in chunks:
                batch_texts.append(c)
                batch_docs.append(doc_id)
            processed += 1
            if len(batch_texts) >= 256:
                vecs = embed_texts(batch_texts)
                _flush(conn, batch_docs, batch_texts, vecs)
                new_chunks += len(batch_texts)
                batch_texts, batch_docs = [], []

        if batch_texts:
            vecs = embed_texts(batch_texts)
            _flush(conn, batch_docs, batch_texts, vecs)
            new_chunks += len(batch_texts)

    return {"files": files_seen, "ingested": processed, "skipped": skipped, "chunks": new_chunks}


def _flush(conn, doc_ids: list[int], texts: list[str], vecs: list[list[float]]) -> None:
    # Group consecutive chunks by doc_id (they already are, since we append per-doc).
    from itertools import groupby

    idx = 0
    pairs = list(zip(doc_ids, texts, vecs))
    for did, group in groupby(pairs, key=lambda x: x[0]):
        group_list = list(group)
        chunk_iter = ((t, v) for _, t, v in group_list)
        insert_chunks(conn, did, chunk_iter)
        idx += len(group_list)
