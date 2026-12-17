"""CLI entry point supporting index, predict, evaluate, view, and mcp commands."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Settings
from .evaluator import evaluate_dataset
from .mcp_server import serve_stdio
from .pipeline import TicketAssistant
from .retriever import HybridRetriever
from .viewer import VALID_ROLES, load_prediction_by_id, render_ticket_view


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m solution", description="AI Support Ticket Assistant")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Build deterministic hybrid & Knowledge Graph index")
    p_index.add_argument("--tickets", required=True, type=Path, help="Path to past_tickets.json")
    p_index.add_argument("--modules", type=Path, default=None, help="Optional modules directory")
    p_index.add_argument("--index-dir", type=Path, default=None, help="Optional output index directory")

    p_pred = sub.add_parser("predict", help="Run ticket assistant on JSONL input")
    p_pred.add_argument("--input", required=True, type=Path, help="Input tickets JSONL path")
    p_pred.add_argument("--output", required=True, type=Path, help="Output predictions JSONL path")

    p_eval = sub.add_parser("evaluate", help="Compute 5 evaluation metrics against gold file")
    p_eval.add_argument("--gold", required=True, type=Path, help="Path to gold tickets JSON")
    p_eval.add_argument("--out", required=True, type=Path, help="Output metrics JSON path")

    p_view = sub.add_parser("view", help="View a single ticket prediction with RBAC enforced")
    p_view.add_argument("--predictions", required=True, type=Path, help="Predictions JSONL path")
    p_view.add_argument("--ticket-id", required=True, help="Ticket ID to display")
    p_view.add_argument("--role", required=True, choices=VALID_ROLES, help="Viewer role")
    p_view.add_argument("--user", default=None, help="Current user ID (for developer role)")
    p_view.add_argument("--assigned-to", default=None, help="Assigned developer ID for this ticket")

    sub.add_parser("mcp", help="Run stdio MCP server")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = Settings.from_env()

    if args.command == "index":
        modules_dir = args.modules or settings.modules_dir
        index_dir = args.index_dir or settings.index_dir
        retriever = HybridRetriever.build_and_save(
            modules_dir=modules_dir,
            past_tickets_path=args.tickets,
            index_dir=index_dir,
        )
        print(
            json.dumps(
                {
                    "status": "ok",
                    "chunks_indexed": len(retriever.chunks),
                    "graph_nodes": retriever.graph.graph.number_of_nodes(),
                    "graph_edges": retriever.graph.graph.number_of_edges(),
                    "index_dir": str(index_dir),
                }
            )
        )
        return 0

    if args.command == "predict":
        assistant = TicketAssistant(settings)
        preds = assistant.predict_jsonl(args.input, args.output)
        print(f"Wrote {len(preds)} prediction(s) to {args.output}")
        return 0

    if args.command == "evaluate":
        metrics = evaluate_dataset(args.gold, args.out, settings)
        print(json.dumps(metrics, indent=2))
        return 0

    if args.command == "view":
        pred = load_prediction_by_id(args.predictions, args.ticket_id)
        view_obj = render_ticket_view(
            pred,
            role=args.role,
            user=args.user,
            assigned_to=args.assigned_to,
        )
        print(json.dumps(view_obj, indent=2, ensure_ascii=False))
        return 0

    if args.command == "mcp":
        serve_stdio()
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
