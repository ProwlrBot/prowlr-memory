from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from . import db as dbmod
from .ingest.notes import ingest_notes
from .ingest.scopes import ingest_scopes
from .ingest.sessions import ingest_sessions
from .retrieve import recall
from . import tutor

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="prowlr — light local RAG over your bounty-work learnings",
)
ingest_app = typer.Typer(no_args_is_help=True, help="Ingest sources into the index")
app.add_typer(ingest_app, name="ingest")
console = Console()


def _summary(name: str, result: dict) -> None:
    console.print(
        f"[bold green]{name}[/]  files={result.get('files',0)}  "
        f"ingested={result.get('ingested',0)}  skipped={result.get('skipped',0)}  "
        f"chunks={result.get('chunks',0)}"
    )


@ingest_app.command("sessions")
def ingest_sessions_cmd() -> None:
    """Ingest Claude Code session JSONL transcripts."""
    with dbmod.session() as conn:
        result = ingest_sessions(conn)
    _summary("sessions", result)


@ingest_app.command("notes")
def ingest_notes_cmd() -> None:
    """Ingest ~/bounty/**/*.md hand-written notes."""
    with dbmod.session() as conn:
        result = ingest_notes(conn)
    _summary("notes", result)


@ingest_app.command("scopes")
def ingest_scopes_cmd() -> None:
    """Ingest bounty-targets-data program scopes."""
    with dbmod.session() as conn:
        result = ingest_scopes(conn)
    _summary("scopes", result)


@ingest_app.command("all")
def ingest_all_cmd() -> None:
    """Ingest everything: sessions + notes + scopes."""
    with dbmod.session() as conn:
        _summary("sessions", ingest_sessions(conn))
        _summary("notes", ingest_notes(conn))
        _summary("scopes", ingest_scopes(conn))


@app.command("ask")
def ask_cmd(
    query: str = typer.Argument(..., help="Natural-language query"),
    k: int = typer.Option(8, "-k", help="Number of results"),
    source: str | None = typer.Option(None, help="Filter by source: session|notes|scopes"),
    target: str | None = typer.Option(None, help="Filter by target"),
) -> None:
    """Search the index and print top-k chunks."""
    with dbmod.session() as conn:
        hits = recall(conn, query, k=k, source=source, target=target)
    if not hits:
        console.print("[yellow]no hits[/]")
        raise typer.Exit(0)
    for i, h in enumerate(hits, 1):
        header = f"[bold]{i}.[/] [cyan]{h.source}[/] · {h.title or h.source_key}  [dim]dist={h.distance:.3f}[/]"
        console.print(header)
        snippet = h.content.strip().replace("\n", " ")
        if len(snippet) > 400:
            snippet = snippet[:400] + "…"
        console.print(f"   {snippet}\n")


@app.command("tutor")
def tutor_cmd(
    topic: str = typer.Argument(..., help="Topic to explain, grounded in your RAG"),
    backend: str = typer.Option("auto", help="Backend: auto|ollama|claude|static"),
    k: int = typer.Option(8, "-k", help="Number of chunks to retrieve"),
) -> None:
    """Humanized tutor-style explanation grounded in your RAG."""
    tutor.explain(topic, backend=backend, k=k)


@app.command("stats")
def stats_cmd() -> None:
    """Show index stats."""
    with dbmod.session() as conn:
        s = dbmod.stats(conn)
    table = Table(title="prowlr index", show_header=True, header_style="bold")
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_row("documents", str(s["documents_total"]))
    table.add_row("chunks", str(s["chunks_total"]))
    for src, n in s["by_source"].items():
        table.add_row(f"  by source · {src}", str(n))
    console.print(table)


if __name__ == "__main__":
    app()
