"""MCP stdio server exposing `prowlr_recall` so Claude can query the index mid-session."""

from __future__ import annotations

import asyncio
import json

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from . import db as dbmod
from .retrieve import recall

server: Server = Server("prowlr-rag")


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="prowlr_recall",
            description=(
                "Recall prior Claude session learnings, hand-written bounty notes, "
                "and bug bounty program scopes from the local prowlr-rag index. "
                "Use this when the user references a past target, program, finding, "
                "or when you want to check if something has been investigated before."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural-language question or keywords",
                    },
                    "k": {
                        "type": "integer",
                        "description": "Max hits to return (default 8)",
                        "default": 8,
                    },
                    "source": {
                        "type": "string",
                        "enum": ["session", "notes", "scopes"],
                        "description": "Optional: restrict to one source type",
                    },
                    "target": {
                        "type": "string",
                        "description": "Optional: filter by target/subdomain",
                    },
                },
                "required": ["query"],
            },
        )
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    if name != "prowlr_recall":
        return [TextContent(type="text", text=f"unknown tool: {name}")]

    query = arguments.get("query", "")
    k = int(arguments.get("k", 8) or 8)
    source = arguments.get("source")
    target = arguments.get("target")

    if not query.strip():
        return [TextContent(type="text", text="query is required")]

    with dbmod.session() as conn:
        hits = recall(conn, query, k=k, source=source, target=target)

    if not hits:
        return [TextContent(type="text", text="no hits")]

    payload = [
        {
            "rank": i + 1,
            "source": h.source,
            "source_key": h.source_key,
            "title": h.title,
            "target": h.target,
            "distance": round(h.distance, 4),
            "content": h.content,
        }
        for i, h in enumerate(hits)
    ]
    return [TextContent(type="text", text=json.dumps(payload, indent=2, ensure_ascii=False))]


async def _run() -> None:
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main() -> None:
    asyncio.run(_run())


if __name__ == "__main__":
    main()
