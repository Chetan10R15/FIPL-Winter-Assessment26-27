"""Evaluation metrics computation strictly following validation/VALIDATION.md."""

from __future__ import annotations

import json
from pathlib import Path

from .config import Settings
from .pipeline import TicketAssistant


def compute_f1(y_true: list[bool], y_pred: list[bool]) -> float:
    """Compute binary F1 with special-case handling from validation/VALIDATION.md."""
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if (not t) and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and (not p))

    n_true_pos = sum(1 for t in y_true if t)
    n_pred_pos = sum(1 for p in y_pred if p)

    if n_pred_pos == 0 and n_true_pos == 0:
        return 1.0
    if n_pred_pos == 0 and n_true_pos > 0:
        return 0.0
    denom = 2 * tp + fp + fn
    if denom == 0:
        return 0.0
    return (2.0 * tp) / denom


def evaluate_dataset(
    gold_path: Path,
    out_path: Path,
    settings: Settings | None = None,
) -> dict:
    """Evaluate TicketAssistant on a gold JSON file and write metrics.json."""
    cfg = settings or Settings.from_env()
    items = json.loads(gold_path.read_text(encoding="utf-8"))
    assistant = TicketAssistant(cfg)

    preds = [assistant.analyze_ticket(item["input"]) for item in items]
    golds = [item["gold"] for item in items]
    n = len(items)

    # 1. solvability_accuracy
    sol_correct = sum(
        1 for p, g in zip(preds, golds) if p.solvable_by_ai.value == g["solvable_by_ai"]
    )
    solvability_accuracy = sol_correct / n if n else 0.0

    # 2. clarity_f1 (positive = unclear, i.e. is_clear is False)
    clarity_true = [not g["is_clear"] for g in golds]
    clarity_pred = [not p.clarity.is_clear for p in preds]
    clarity_f1 = compute_f1(clarity_true, clarity_pred)

    # 3. technical_routing_f1 (positive = requires_technical_team is True)
    tech_true = [bool(g["requires_technical_team"]) for g in golds]
    tech_pred = [bool(p.requires_technical_team) for p in preds]
    technical_routing_f1 = compute_f1(tech_true, tech_pred)

    # 4. citation_hit_rate (only over tickets with non-empty gold relevant_source_ids)
    non_empty_gold = [
        (p, set(g.get("relevant_source_ids") or []))
        for p, g in zip(preds, golds)
        if g.get("relevant_source_ids")
    ]
    if non_empty_gold:
        hits = sum(
            1
            for p, gold_ids in non_empty_gold
            if any(c.id in gold_ids for c in p.citations)
        )
        citation_hit_rate = hits / len(non_empty_gold)
    else:
        citation_hit_rate = 0.0

    # 5. avg_cost_usd_per_ticket
    avg_cost = sum(p.telemetry.cost_usd for p in preds) / n if n else 0.0

    metrics_obj = {
        "schema_version": "1.0",
        "candidate_name": cfg.candidate_name,
        "dataset": gold_path.name,
        "n_tickets": n,
        "metrics": {
            "solvability_accuracy": round(solvability_accuracy, 4),
            "clarity_f1": round(clarity_f1, 4),
            "technical_routing_f1": round(technical_routing_f1, 4),
            "citation_hit_rate": round(citation_hit_rate, 4),
            "avg_cost_usd_per_ticket": round(avg_cost, 4),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics_obj, indent=2) + "\n", encoding="utf-8")
    return metrics_obj
