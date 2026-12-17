"""Pydantic schemas matching data/schema/*.json contracts."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class TicketInput(BaseModel):
    """Incoming support ticket matching ticket_input.schema.json."""

    ticket_id: str
    created_at: str
    client_id: str
    priority: Optional[Literal["P1", "P2", "P3", "P4"]] = None
    module: Optional[str] = None
    subject: str
    description: str
    attachments_text: Optional[str] = None


class SolvableByAI(BaseModel):
    value: bool
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(max_length=400)


class Clarity(BaseModel):
    is_clear: bool
    missing_information: list[str]
    suggested_rewrite: Optional[str] = None


class Classification(BaseModel):
    module: Literal["finance", "inventory", "sales", "procurement", "hr_payroll", "other"]


class PublicSolution(BaseModel):
    summary: str
    steps: list[str]
    audience: Literal["client", "functional", "support", "developer"]


class TechnicalSolution(BaseModel):
    root_cause_hypothesis: str
    fix_steps: list[str]
    affected_components: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    source_type: Literal["ticket", "module_note"]
    id: str
    relevance: float = Field(ge=0.0, le=1.0)
    quote: Optional[str] = Field(default=None, max_length=500)


class Telemetry(BaseModel):
    latency_ms: float = Field(ge=0.0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0.0)
    model: str


class TicketPrediction(BaseModel):
    """Full prediction object matching prediction.schema.json."""

    ticket_id: str
    solvable_by_ai: SolvableByAI
    clarity: Clarity
    classification: Classification
    requires_technical_team: bool
    visibility: Literal["direct", "technical_restricted", "manual"]
    solution: Optional[PublicSolution] = None
    technical_solution: Optional[TechnicalSolution] = None
    citations: list[Citation]
    similar_ticket_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    telemetry: Telemetry
    debug: Optional[dict[str, Any]] = None
