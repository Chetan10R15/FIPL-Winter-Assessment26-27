"""Knowledge base loader for past tickets and support module notes."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import ERP_MODULES, MODULE_NOTE_IDS

ERROR_CODE_RE = re.compile(r"\b[A-Z]{2,5}(?:-[A-Z0-9]{2,10})+\b")
TECH_ID_RE = re.compile(
    r"\b(?:HF-\d+\.\d+\.\d+-\d+|[A-Z]{2,}(?:_[A-Z0-9]{2,})+|[a-z]+(?:-[a-z]+)*-(?:worker|renderer|handler|spooler|refresher))\b"
)

ERROR_PREFIX_TO_MODULE = {
    "FIN": "finance",
    "INV": "inventory",
    "SAL": "sales",
    "PRC": "procurement",
    "HR": "hr_payroll",
}

# Domain vocabulary anchors derived from module responsibilities for cleaning noisy portal tags
MODULE_ANCHOR_TERMS: dict[str, set[str]] = {
    "finance": {
        "bill", "bills", "supplier", "month", "reopen", "cash", "book", "cancelled",
        "voided", "voucher", "petty", "receipt", "bank", "statement", "trial",
        "balance", "expense", "claim", "payment", "matching", "rounding", "pdf", "csv",
    },
    "inventory": {
        "stock", "store", "stores", "goods", "receipt", "valuation", "value", "count",
        "batch", "crate", "crates", "shelf", "shelves", "use-by", "expired", "loan",
        "tool", "serial", "pallet", "label", "carton", "transfer", "reservation", "reserved",
    },
    "sales": {
        "customer", "order", "orders", "delivery", "credit", "invoice", "government",
        "einv", "quote", "quotes", "discount", "price", "rate", "packing", "picking",
        "return", "returns", "language", "salesperson", "carton",
    },
    "procurement": {
        "purchase", "buyer", "buying", "supplier", "quote", "quotations", "requisition",
        "approver", "approval", "goods", "received", "surplus", "extra", "catalogue",
        "catalog", "mapping", "pack", "declined", "po",
    },
    "hr_payroll": {
        "employee", "staff", "hr", "payroll", "pay", "payslip", "payslips", "slip",
        "slips", "salary", "wages", "joining", "leave", "attendance", "clock",
        "emergency", "contact", "badge", "department", "contract", "night", "shift",
    },
}

OUT_OF_SCOPE_SOLUTION_MARKERS = (
    "project team",
    "account manager",
    "client's it",
    "client it",
    "outside erp support",
    "commercial quotation",
    "licence renewal",
)


@dataclass
class KBChunk:
    """A searchable unit in the knowledge base (past ticket or module note chunk)."""

    chunk_id: str
    parent_id: str  # e.g. T-10001 or MOD-FINANCE
    source_type: str  # "ticket" or "module_note"
    module: str
    title: str
    text: str
    full_context: str
    error_codes: list[str] = field(default_factory=list)
    config_keys: list[str] = field(default_factory=list)
    technical_ids: list[str] = field(default_factory=list)
    resolved_by_role: str = "support"
    requires_developer: bool = False
    is_out_of_scope: bool = False
    was_unclear: bool = False
    public_solution: str = ""
    developer_solution: str = ""
    resolution_steps: list[str] = field(default_factory=list)
    root_cause: str = ""
    is_bullet_chunk: bool = False


def extract_error_codes(text: str) -> list[str]:
    """Extract standardized error codes (excluding hotfix IDs like HF-9.2.6-044)."""
    codes = []
    for m in ERROR_CODE_RE.findall(text):
        if m.startswith("HF-") or m.startswith("T-") or m.startswith("C-") or m.startswith("MOD-"):
            continue
        if m not in codes:
            codes.append(m)
    return codes


def extract_technical_ids(text: str) -> list[str]:
    """Extract technical component/hotfix/lock identifiers from text."""
    seen: list[str] = []
    for m in TECH_ID_RE.findall(text):
        if m not in seen:
            seen.append(m)
    return seen


def split_developer_solution(solution: str, resolved_by_role: str) -> tuple[str, str]:
    """Separate safe public context from developer-only fix instructions."""
    if resolved_by_role != "developer":
        return solution.strip(), ""

    marker = re.search(r"Assigned developer only\s*[:,]?\s*", solution, re.I)
    if marker:
        public_part = solution[: marker.start()].strip()
        dev_part = solution[marker.end() :].strip()
        if not public_part:
            public_part = "This issue requires investigation by the technical team."
        return public_part, dev_part

    return "This issue requires investigation by the technical team.", solution.strip()


def infer_true_module(
    text: str,
    error_codes: list[str],
    portal_module: str | None,
    is_out_of_scope: bool = False,
) -> str:
    """Infer true ERP module from error codes and text, treating portal_module as noisy."""
    for code in error_codes:
        prefix = code.split("-", 1)[0]
        if prefix in ERROR_PREFIX_TO_MODULE:
            return ERROR_PREFIX_TO_MODULE[prefix]

    tokens = set(re.findall(r"[a-z]+(?:-[a-z]+)?", text.lower()))
    scores: dict[str, float] = {m: 0.0 for m in ERP_MODULES}
    for mod, anchors in MODULE_ANCHOR_TERMS.items():
        scores[mod] = float(len(tokens & anchors))

    # Disambiguate shared terms using strong module-specific signals
    if "payslip" in tokens or "payroll" in tokens or "attendance" in tokens or "leave" in tokens or "employee" in tokens:
        scores["hr_payroll"] += 3.0
    if "supplier" in tokens and ("bill" in tokens or "trial" in tokens or "cash" in tokens or "bank" in tokens):
        scores["finance"] += 2.0
    if "supplier" in tokens and ("purchase" in tokens or "buyer" in tokens or "requisition" in tokens or "catalogue" in tokens):
        scores["procurement"] += 2.0
    if "customer" in tokens and ("credit" in tokens or "delivery" in tokens or "discount" in tokens or "invoice" in tokens):
        scores["sales"] += 2.0
    if "stock" in tokens and ("store" in tokens or "stores" in tokens or "crate" in tokens or "shelf" in tokens or "serial" in tokens):
        scores["inventory"] += 2.0

    best_mod = max(ERP_MODULES, key=lambda m: scores[m])
    if scores[best_mod] >= 1.5:
        return best_mod

    if is_out_of_scope:
        return "other"

    if portal_module in ERP_MODULES:
        return portal_module
    return "other"


def load_module_notes(modules_dir: Path) -> list[KBChunk]:
    """Load and chunk module notes into full-note + bullet/paragraph chunks."""
    chunks: list[KBChunk] = []
    for mod in ERP_MODULES:
        file_path = modules_dir / f"{mod}.txt"
        if not file_path.exists():
            continue
        mod_id = MODULE_NOTE_IDS[mod]
        raw = file_path.read_text(encoding="utf-8").replace("\r\n", "\n").strip()
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]

        # Full document chunk
        chunks.append(
            KBChunk(
                chunk_id=mod_id,
                parent_id=mod_id,
                source_type="module_note",
                module=mod,
                title=f"{mod} support notes",
                text=raw,
                full_context=raw,
                public_solution=raw,
                is_bullet_chunk=False,
            )
        )

        # Individual bullet and flow paragraph chunks for high-precision matching
        bullet_idx = 0
        para_idx = 0
        for ln in lines[1:]:  # skip rough title line
            if ln.startswith("- "):
                bullet_idx += 1
                bullet_text = ln[2:].strip()
                chunks.append(
                    KBChunk(
                        chunk_id=f"{mod_id}#B{bullet_idx}",
                        parent_id=mod_id,
                        source_type="module_note",
                        module=mod,
                        title=f"{mod} common issue",
                        text=bullet_text,
                        full_context=bullet_text,
                        public_solution=bullet_text,
                        is_bullet_chunk=True,
                    )
                )
            elif not ln.endswith(":"):
                para_idx += 1
                chunks.append(
                    KBChunk(
                        chunk_id=f"{mod_id}#P{para_idx}",
                        parent_id=mod_id,
                        source_type="module_note",
                        module=mod,
                        title=f"{mod} workflow note",
                        text=ln,
                        full_context=ln,
                        public_solution=ln,
                        is_bullet_chunk=True,
                    )
                )
    return chunks


def load_past_tickets(past_tickets_path: Path) -> list[KBChunk]:
    """Load past_tickets.json into clean KBChunk records."""
    raw_tickets = json.loads(past_tickets_path.read_text(encoding="utf-8"))
    chunks: list[KBChunk] = []

    for item in raw_tickets:
        tid = item["ticket_id"]
        subj = item.get("subject", "")
        desc = item.get("description", "")
        att = item.get("attachments_text") or ""
        root_cause = item.get("root_cause", "")
        sol = item.get("solution", "")
        steps = item.get("resolution_steps") or []
        role = item.get("resolved_by_role", "support")
        error_codes = list(item.get("error_codes") or [])
        config_keys = list(item.get("config_keys") or [])

        combined_all = " ".join(p for p in (subj, desc, att, root_cause, sol, " ".join(steps)) if p)
        for code in extract_error_codes(combined_all):
            if code not in error_codes:
                error_codes.append(code)

        tech_ids = extract_technical_ids(combined_all)
        is_oos = any(marker in sol.lower() for marker in OUT_OF_SCOPE_SOLUTION_MARKERS)
        was_unclear = sol.lower().startswith("after asking") or any(
            s.lower().startswith("ask ") for s in steps
        )

        true_mod = infer_true_module(
            text=f"{subj} {desc} {root_cause} {sol}",
            error_codes=error_codes,
            portal_module=item.get("module"),
            is_out_of_scope=is_oos,
        )

        public_sol, dev_sol = split_developer_solution(sol, role)

        # Searchable text emphasizes symptom + root_cause + error codes + public summary
        # (never indexing raw developer fix commands into public match text unnecessarily, though root cause helps)
        search_text = "\n".join(
            p for p in (subj, desc, att, root_cause, " ".join(error_codes), public_sol) if p.strip()
        )

        chunks.append(
            KBChunk(
                chunk_id=tid,
                parent_id=tid,
                source_type="ticket",
                module=true_mod,
                title=subj,
                text=search_text,
                full_context=f"{subj}\n{desc}\nRoot cause: {root_cause}\nSolution: {public_sol}",
                error_codes=error_codes,
                config_keys=config_keys,
                technical_ids=tech_ids,
                resolved_by_role=role,
                requires_developer=(role == "developer"),
                is_out_of_scope=is_oos,
                was_unclear=was_unclear,
                public_solution=public_sol,
                developer_solution=dev_sol,
                resolution_steps=steps,
                root_cause=root_cause,
                is_bullet_chunk=False,
            )
        )
    return chunks


def load_full_kb(modules_dir: Path, past_tickets_path: Path) -> list[KBChunk]:
    """Load both module note chunks and past ticket chunks."""
    return load_past_tickets(past_tickets_path) + load_module_notes(modules_dir)
