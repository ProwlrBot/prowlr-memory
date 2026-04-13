from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Iterator

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from . import db as dbmod
from .retrieve import Hit, recall

SYSTEM_PROMPT = (
    "You are a teaching assistant explaining bug bounty / security concepts "
    "grounded ONLY in the provided RAG context. Cite source ids like [1], [2] "
    "inline. Never invent. If context is thin, say so. 3-4 short paragraphs "
    "max. Plain English, no buzzwords."
)

console = Console()


def pick_backend() -> str:
    """Choose a backend: ollama → claude → static."""
    # Ollama: cheap ping
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags")
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            if resp.status == 200:
                return "ollama"
    except Exception:
        pass
    if os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY"):
        return "claude"
    return "static"


def _format_context(hits: list[Hit]) -> str:
    blocks: list[str] = []
    for i, h in enumerate(hits, 1):
        label = h.title or h.source_key
        body = h.content.strip()
        if len(body) > 1200:
            body = body[:1200] + "…"
        blocks.append(f"[{i}] source={h.source} path={h.source_key} title={label}\n{body}")
    return "\n\n---\n\n".join(blocks)


def _build_user_prompt(topic: str, context: str) -> str:
    return (
        f"Topic: {topic}\n\n"
        f"RAG context (numbered sources):\n\n{context}\n\n"
        "Write a patient 3-4 paragraph tutor-style explanation of the topic, "
        "grounded ONLY in the numbered sources above. Cite with [n] inline. "
        "If the context does not actually cover the topic, say so plainly."
    )


def _stream_ollama(topic: str, context: str) -> Iterator[str]:
    model = os.environ.get("KILN_OLLAMA_MODEL", "llama3.2:3b")
    payload = {
        "model": model,
        "prompt": _build_user_prompt(topic, context),
        "system": SYSTEM_PROMPT,
        "stream": True,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            chunk = obj.get("response", "")
            if chunk:
                yield chunk
            if obj.get("done"):
                break


def _stream_claude(topic: str, context: str) -> Iterator[str]:
    try:
        from anthropic import Anthropic  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("anthropic SDK not installed; pip install anthropic") from e

    oauth = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")
    if oauth:
        client = Anthropic(auth_token=oauth)
    else:
        client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    model = os.environ.get("ANTHROPIC_MODEL", "claude-opus-4-5")

    with client.messages.stream(
        model=model,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": _build_user_prompt(topic, context)}],
    ) as stream:
        for text in stream.text_stream:
            if text:
                yield text


def _print_sources(hits: list[Hit]) -> None:
    console.print("\n[bold]## Sources[/bold]")
    for i, h in enumerate(hits, 1):
        snippet = h.content.strip().replace("\n", " ")
        if len(snippet) > 160:
            snippet = snippet[:160] + "…"
        console.print(f'  [dim]\\[{i}][/dim] [cyan]{h.source_key}[/cyan]  "{snippet}"')


def explain(topic: str, *, backend: str = "auto", k: int = 8) -> None:
    """Retrieve top-k chunks for `topic` and stream a humanized tutor explanation."""
    with dbmod.session() as conn:
        hits = recall(conn, topic, k=k)

    if not hits:
        console.print(
            Panel(
                "[yellow]No matching chunks in your RAG.[/]\n"
                "Run [bold]prowlr ingest all[/] first to populate the index.",
                title=f"tutor · {topic}",
                border_style="yellow",
            )
        )
        return

    chosen = pick_backend() if backend == "auto" else backend
    context = _format_context(hits)

    console.print(Panel.fit(f"[bold]# {topic}[/bold]\n[dim]backend={chosen} · k={len(hits)}[/dim]"))
    console.print("\n[bold]## What you actually learned (from your RAG)[/bold]\n")

    if chosen == "static":
        console.print(
            "[dim]No LLM backend available; printing retrieved context verbatim.[/dim]\n"
        )
        console.print(Markdown(context))
        _print_sources(hits)
        return

    stream: Iterator[str]
    try:
        if chosen == "ollama":
            stream = _stream_ollama(topic, context)
        elif chosen == "claude":
            stream = _stream_claude(topic, context)
        else:
            raise ValueError(f"unknown backend: {chosen}")
        for chunk in stream:
            console.print(chunk, end="", highlight=False, soft_wrap=True)
        console.print()
    except (urllib.error.URLError, RuntimeError, KeyError) as e:
        console.print(f"\n[red]backend {chosen} failed:[/] {e}")
        console.print("[dim]falling back to static context dump[/dim]\n")
        console.print(Markdown(context))

    _print_sources(hits)
