"""Minimal stdio JSON-RPC MCP server exposing knowledge-base search and ticket analysis tools."""

from __future__ import annotations

import json
import sys
from typing import Any

from .config import Settings
from .pipeline import TicketAssistant
from .viewer import render_ticket_view


def _tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "name": "search_kb",
            "description": "Search the ERP knowledge base (past tickets and module notes) using hybrid + GraphRAG retrieval.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query or symptom text"},
                    "top_k": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        },
        {
            "name": "analyze_ticket",
            "description": "Analyze a support ticket and return role-filtered view respecting R5 access control.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ticket": {"type": "object", "description": "Ticket JSON matching ticket_input.schema.json"},
                    "role": {"type": "string", "enum": ["client", "support", "functional", "developer"], "default": "support"},
                    "user": {"type": "string"},
                    "assigned_to": {"type": "string"},
                },
                "required": ["ticket"],
            },
        },
    ]


def handle_rpc_request(req: dict[str, Any], assistant: TicketAssistant) -> dict[str, Any] | None:
    """Handle one MCP JSON-RPC 2.0 request."""
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "erp-ticket-assistant", "version": "1.0.0"},
            },
        }
    if method == "notifications/initialized":
        return None
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": _tool_definitions()}}
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "search_kb":
            res = assistant.retriever.retrieve(str(args["query"]), top_k=int(args.get("top_k", 5)))
            hits = [
                {
                    "id": c.id,
                    "source_type": c.source_type,
                    "module": c.module,
                    "score": c.score,
                    "summary": c.chunk.public_solution,
                }
                for c in res.candidates
            ]
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(hits, indent=2)}]},
            }
        if name == "analyze_ticket":
            pred = assistant.analyze_ticket(args["ticket"]).model_dump()
            view = render_ticket_view(
                pred,
                role=str(args.get("role", "support")),
                user=args.get("user"),
                assigned_to=args.get("assigned_to"),
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(view, indent=2)}]},
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Unknown tool: {name}"},
        }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio() -> None:
    """Run blocking stdio MCP JSON-RPC loop."""
    assistant = TicketAssistant(Settings.from_env())
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        resp = handle_rpc_request(req, assistant)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
