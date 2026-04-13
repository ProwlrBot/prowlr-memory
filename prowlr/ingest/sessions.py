"""Ingest Claude Code session JSONL transcripts.

A session file is `{project}/{session_id}.jsonl` with heterogeneous line types:
  - permission-mode, file-history-snapshot, skill_listing, deferred_tools_delta, ...
  - user/assistant message lines with `message.role` and `message.content`

We only care about user + assistant messages. Content can be a string OR a list of
content blocks (text/tool_use/tool_result). We flatten to plain text per message,
then group sequential messages per session into one document.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..chunking import chunk_text
from ..config import CLAUDE_PROJECTS_DIR
from ..db import insert_chunks, upsert_document
from ..embed import embed_texts

SOURCE = "session"


@dataclass
class Turn:
    role: str
    text: str


def _flatten_content(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                parts.append(block.get("text", ""))
            elif btype == "tool_use":
                name = block.get("name", "tool")
                inp = block.get("input", {})
                try:
                    inp_str = json.dumps(inp)[:400]
                except Exception:
                    inp_str = str(inp)[:400]
                parts.append(f"[tool_use {name}] {inp_str}")
            elif btype == "tool_result":
                content_val = block.get("content")
                if isinstance(content_val, list):
                    inner = " ".join(
                        b.get("text", "") for b in content_val if isinstance(b, dict) and b.get("type") == "text"
                    )
                else:
                    inner = str(content_val or "")
                parts.append(f"[tool_result] {inner[:800]}")
        return "\n".join(p for p in parts if p)
    return str(content)


def parse_session(path: Path) -> list[Turn]:
    turns: list[Turn] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                msg = obj.get("message")
                if not isinstance(msg, dict):
                    continue
                role = msg.get("role")
                if role not in ("user", "assistant"):
                    continue
                text = _flatten_content(msg.get("content"))
                text = text.strip()
                if text:
                    turns.append(Turn(role=role, text=text))
    except FileNotFoundError:
        return []
    return turns


def _render(turns: list[Turn]) -> str:
    return "\n\n".join(f"[{t.role}]\n{t.text}" for t in turns)


def discover_session_files(projects_dir: Path = CLAUDE_PROJECTS_DIR) -> list[Path]:
    if not projects_dir.exists():
        return []
    return sorted(projects_dir.glob("*/*.jsonl"))


def ingest_sessions(conn, projects_dir: Path = CLAUDE_PROJECTS_DIR) -> dict:
    files = discover_session_files(projects_dir)
    processed = 0
    new_chunks = 0
    skipped = 0
    for path in files:
        mtime = path.stat().st_mtime
        session_id = path.stem
        project = path.parent.name
        source_key = f"{project}/{session_id}"

        turns = parse_session(path)
        if not turns:
            skipped += 1
            continue

        doc_id, is_new = upsert_document(
            conn,
            source=SOURCE,
            source_key=source_key,
            title=f"Claude session {session_id[:8]} ({project})",
            target=None,
            metadata={"project": project, "session_id": session_id, "turns": len(turns)},
            mtime=mtime,
        )
        if not is_new:
            skipped += 1
            continue

        rendered = _render(turns)
        chunks = chunk_text(rendered)
        if not chunks:
            skipped += 1
            continue
        vecs = embed_texts(chunks)
        n = insert_chunks(conn, doc_id, zip(chunks, vecs))
        new_chunks += n
        processed += 1

    return {"files": len(files), "ingested": processed, "skipped": skipped, "chunks": new_chunks}
