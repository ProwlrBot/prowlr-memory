from __future__ import annotations

import os
from pathlib import Path

HOME = Path.home()

PROWLR_DIR = Path(os.environ.get("PROWLR_DIR", HOME / ".prowlr"))
DB_PATH = Path(os.environ.get("PROWLR_DB", PROWLR_DIR / "prowlr.db"))

CLAUDE_PROJECTS_DIR = Path(
    os.environ.get("PROWLR_CLAUDE_PROJECTS", HOME / ".claude" / "projects")
)
BOUNTY_NOTES_DIR = Path(os.environ.get("PROWLR_NOTES_DIR", HOME / "bounty"))
BOUNTY_TARGETS_DATA_DIR = Path(
    os.environ.get("PROWLR_BTD_DIR", HOME / "bounty-targets-data" / "data")
)

EMBED_MODEL = os.environ.get("PROWLR_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_DIM = 384

CHUNK_CHARS = 900
CHUNK_OVERLAP = 150


def ensure_dirs() -> None:
    PROWLR_DIR.mkdir(parents=True, exist_ok=True)
