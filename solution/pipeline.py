"""End-to-end TicketAssistant orchestrator with caching and fault-tolerant prediction."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from .classifier import TicketClassifier
from .config import MODULE_NOTE_IDS, Settings
from .llm_client import LLMClient
from .retriever import HybridRetriever
from .schemas import (
    Clarity,
    Classification,
    SolvableByAI,
    Telemetry,
    TicketInput,
    TicketPrediction,
)
from .security import sanitize_ticket_text
from .synthesizer import synthesize_prediction


class TicketAssistant:
    """Orchestrates sanitization, hybrid+GraphRAG retrieval, triage, synthesis, and telemetry."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self._ensure_index()
        self.retriever = HybridRetriever.load(self.settings.index_dir)
        self.classifier = TicketClassifier(self.retriever.chunks)
        self.llm = LLMClient(self.settings)
        self.valid_kb_ids: set[str] = {ch.parent_id for ch in self.retriever.chunks} | set(
            MODULE_NOTE_IDS.values()
        )
        self._cache: dict[str, dict] = {}

    def _ensure_index(self) -> None:
        idx = self.settings.index_dir
        required = (
            idx / "kb_store.json",
            idx / "knowledge_graph.json",
            idx / "retriever_artifacts.pkl",
        )
        if not all(p.exists() for p in required):
            HybridRetriever.build_and_save(
                modules_dir=self.settings.modules_dir,
                past_tickets_path=self.settings.past_tickets_path,
                index_dir=idx,
            )

    def _cache_key(self, ticket: TicketInput) -> str:
        payload = json.dumps(
            {
                "subject": ticket.subject,
                "description": ticket.description,
                "attachments_text": ticket.attachments_text,
                "provider": self.settings.llm_provider,
                "model": self.settings.llm_model,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def analyze_ticket(self, raw_ticket: dict) -> TicketPrediction:
        """Analyze a single ticket dict and always return a schema-valid TicketPrediction."""
        t0 = time.perf_counter()
        try:
            ticket = TicketInput(**raw_ticket)

            if self.settings.enable_cache:
                ck = self._cache_key(ticket)
                if ck in self._cache:
                    cached = dict(self._cache[ck])
                    cached["ticket_id"] = ticket.ticket_id
                    cached["telemetry"] = dict(cached["telemetry"])
                    cached["telemetry"]["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                    cached["telemetry"]["cost_usd"] = 0.0
                    cached["telemetry"]["input_tokens"] = 0
                    cached["telemetry"]["output_tokens"] = 0
                    return TicketPrediction(**cached)

            sanitized = sanitize_ticket_text(
                ticket.subject, ticket.description, ticket.attachments_text
            )
            retrieval = self.retriever.retrieve(
                sanitized.combined_text, top_k=self.settings.retrieval_top_k
            )
            triage = self.classifier.triage(ticket, sanitized, retrieval, llm=self.llm)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            pred = synthesize_prediction(
                ticket=ticket,
                sanitized=sanitized,
                retrieval=retrieval,
                triage=triage,
                valid_kb_ids=self.valid_kb_ids,
                llm=self.llm,
                latency_ms=latency_ms,
            )

            if self.settings.enable_cache:
                self._cache[self._cache_key(ticket)] = pred.model_dump()

            return pred
        except Exception as exc:
            # Never skip a ticket on error; emit safe manual fallback matching prediction.schema.json
            latency_ms = (time.perf_counter() - t0) * 1000.0
            tid = str(raw_ticket.get("ticket_id", "T-0000"))
            return TicketPrediction(
                ticket_id=tid,
                solvable_by_ai=SolvableByAI(
                    value=False,
                    confidence=0.0,
                    reason=f"Processing fallback triggered ({type(exc).__name__}); routed for manual review.",
                ),
                clarity=Clarity(
                    is_clear=False,
                    missing_information=["manual triage required"],
                    suggested_rewrite="Please review this ticket manually.",
                ),
                classification=Classification(module="other"),
                requires_technical_team=False,
                visibility="manual",
                solution=None,
                technical_solution=None,
                citations=[],
                similar_ticket_ids=[],
                confidence=0.0,
                telemetry=Telemetry(
                    latency_ms=round(latency_ms, 2),
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    model=self.settings.llm_model,
                ),
                debug={"error": str(exc)},
            )

    def predict_jsonl(self, input_path: Path, output_path: Path) -> list[TicketPrediction]:
        """Read input JSONL and write one prediction JSON object per line."""
        predictions: list[TicketPrediction] = []
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(input_path, "r", encoding="utf-8") as fin, open(
            output_path, "w", encoding="utf-8"
        ) as fout:
            for line in fin:
                if not line.strip():
                    continue
                raw = json.loads(line)
                pred = self.analyze_ticket(raw)
                predictions.append(pred)
                fout.write(json.dumps(pred.model_dump(), ensure_ascii=False) + "\n")
        return predictions
