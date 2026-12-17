"""Role-based access control (RBAC) view renderer enforcing R5 privacy rules."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .security import redact_technical_leaks

VALID_ROLES = ("client", "support", "functional", "developer")


def render_ticket_view(
    prediction: dict[str, Any],
    role: str,
    user: str | None = None,
    assigned_to: str | None = None,
) -> dict[str, Any]:
    """Return ONLY the fields the given viewer role/identity is allowed to see (R5)."""
    role_norm = role.strip().lower()
    if role_norm not in VALID_ROLES:
        raise ValueError(f"Invalid role {role!r}; must be one of {VALID_ROLES}")

    is_assigned_developer = (
        role_norm == "developer"
        and bool(user and user.strip())
        and bool(assigned_to and assigned_to.strip())
        and user.strip() == assigned_to.strip()
    )

    requires_tech = bool(prediction.get("requires_technical_team", False))
    visibility = prediction.get("visibility", "manual")

    # Sanitize public solution defensively before rendering
    raw_solution = prediction.get("solution")
    safe_solution = None
    if isinstance(raw_solution, dict):
        s_sum, s_steps, _ = redact_technical_leaks(
            str(raw_solution.get("summary", "")),
            [str(x) for x in (raw_solution.get("steps") or [])],
        )
        safe_solution = {
            "summary": s_sum,
            "steps": s_steps,
            "audience": raw_solution.get("audience", "client"),
        }

    base_view: dict[str, Any] = {
        "ticket_id": prediction["ticket_id"],
        "viewer_role": role_norm,
        "visibility": visibility,
        "classification": prediction.get("classification"),
        "clarity": prediction.get("clarity"),
        "solution": safe_solution,
    }

    if role_norm == "client":
        if visibility == "manual":
            base_view["status"] = "Routed to our support team for manual handling."
        elif requires_tech:
            base_view["status"] = "This ticket has been escalated to the technical team."
        else:
            base_view["status"] = "Standard support response."
        return base_view

    # Staff roles (support, functional, or unassigned developer)
    base_view["solvable_by_ai"] = prediction.get("solvable_by_ai")
    base_view["requires_technical_team"] = requires_tech
    base_view["citations"] = prediction.get("citations", [])
    base_view["similar_ticket_ids"] = prediction.get("similar_ticket_ids", [])
    base_view["confidence"] = prediction.get("confidence")

    if not is_assigned_developer:
        if requires_tech:
            base_view["technical_notice"] = (
                "This ticket requires technical intervention. Developer fix is restricted to the assigned developer."
            )
            base_view["non_technical_summary"] = (
                safe_solution["summary"]
                if safe_solution
                else "Escalated to the technical team."
            )
        return base_view

    # Assigned developer ONLY: receives technical_solution as well
    base_view["assigned_developer"] = user.strip()  # type: ignore[union-attr]
    base_view["technical_solution"] = prediction.get("technical_solution")
    return base_view


def load_prediction_by_id(predictions_path: Path, ticket_id: str) -> dict[str, Any]:
    """Find a ticket prediction in a JSONL file by ticket_id."""
    with open(predictions_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("ticket_id") == ticket_id:
                return obj
    raise KeyError(f"Ticket ID {ticket_id!r} not found in {predictions_path}")
