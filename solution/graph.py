"""NetworkX Knowledge Graph linking modules, error codes, technical IDs, concepts, and KB items."""

from __future__ import annotations

import json
import re
from pathlib import Path

import networkx as nx
from networkx.readwrite import json_graph

from .config import ERP_MODULES, MODULE_NOTE_IDS
from .kb_loader import KBChunk, extract_error_codes

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "don", "for", "from",
    "had", "has", "have", "he", "her", "here", "his", "how", "i", "if", "in", "is", "it", "its",
    "no", "not", "of", "on", "or", "our", "out", "pls", "please", "see", "she", "so",
    "that", "the", "their", "them", "then", "there", "these", "they", "this", "to",
    "too", "up", "us", "use", "want", "was", "we", "were", "what", "when", "where", "which", "who",
    "why", "will", "with", "without", "would", "yet", "you", "your", "still", "only", "one",
    "same", "after", "before", "cannot", "cant", "wont", "help", "check", "issue",
    "problem", "wrong", "again", "urgent", "needs", "need", "page", "screen", "item",
    "system", "data", "using", "used", "make", "made", "show", "shows", "get", "set",
}

SYNONYMS: dict[str, str] = {
    "voided": "cancelled",
    "canceled": "cancelled",
    "cancel": "cancelled",
    "box": "carton",
    "boxes": "carton",
    "cartons": "carton",
    "slip": "payslip",
    "slips": "payslip",
    "payslips": "payslip",
    "rate": "price",
    "rates": "price",
    "prices": "price",
    "surplus": "extra",
    "excess": "extra",
    "recipient": "email",
    "recipients": "email",
    "emails": "email",
    "shortened": "zeroes",
    "zeros": "zeroes",
    "doubled": "twice",
    "double": "twice",
    "blank": "empty",
    "day": "date",
    "days": "date",
    "dates": "date",
    "client": "customer",
    "clients": "customer",
    "customers": "customer",
    "vendor": "supplier",
    "suppliers": "supplier",
    "buying": "purchase",
    "catalogue": "catalog",
    "bills": "bill",
    "orders": "order",
    "parts": "part",
    "labels": "label",
    "shelves": "shelf",
    "counts": "count",
    "records": "record",
    "amounts": "amount",
    "totals": "total",
    "numbers": "number",
    "rows": "row",
    "lines": "line",
    "files": "file",
    "uploads": "upload",
    "imports": "import",
    "exports": "export",
    "prints": "print",
    "printed": "print",
    "printing": "print",
    "approvals": "approval",
    "approved": "approval",
    "approve": "approval",
    "approver": "approval",
    "payments": "payment",
    "paid": "payment",
    "employees": "employee",
    "staff": "employee",
    "workers": "employee",
    "leaves": "leave",
    "attendances": "attendance",
    "deliveries": "delivery",
    "transfers": "transfer",
    "batches": "batch",
    "crates": "crate",
    "vouchers": "voucher",
    "claims": "claim",
    "quotes": "quote",
    "discounts": "discount",
    "expired": "use-by",
    "use-by": "use-by",
    "old": "previous",
    "older": "previous",
    "retired": "previous",
    "departed": "left",
    "pressed": "click",
    "press": "click",
    "clicks": "click",
    "two": "twice",
    "duplicate": "twice",
    "duplicates": "twice",
    "remained": "remains",
    "missing": "absent",
    "hides": "hide",
    "hidden": "hide",
}


def normalize_token(tok: str) -> str:
    """Normalize and apply light domain synonym folding."""
    t = tok.lower().strip("-_")
    if t in SYNONYMS:
        return SYNONYMS[t]
    if len(t) > 4 and t.endswith("ing"):
        stem = t[:-3]
        return SYNONYMS.get(stem, stem)
    if len(t) > 4 and t.endswith("ed"):
        stem = t[:-2]
        return SYNONYMS.get(stem, stem)
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        stem = t[:-1]
        return SYNONYMS.get(stem, stem)
    return t


def extract_concepts(text: str) -> list[str]:
    """Extract normalized domain concept tokens and bigrams from text."""
    raw_tokens = re.findall(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)?", text.lower())
    norm_tokens: list[str] = []
    for tok in raw_tokens:
        if len(tok) < 3 or tok.isdigit():
            continue
        nt = normalize_token(tok)
        if nt not in STOPWORDS and len(nt) >= 3:
            norm_tokens.append(nt)

    concepts: list[str] = []
    seen: set[str] = set()
    for t in norm_tokens:
        if t not in seen:
            seen.add(t)
            concepts.append(t)
    for a, b in zip(norm_tokens, norm_tokens[1:]):
        if a != b:
            bg = f"{a}_{b}"
            if bg not in seen:
                seen.add(bg)
                concepts.append(bg)
    return concepts


class KnowledgeGraph:
    """Heterogeneous GraphRAG store over modules, error codes, technical keys, concepts, and KB chunks."""

    def __init__(self, graph: nx.Graph | None = None) -> None:
        self.graph: nx.Graph = graph if graph is not None else nx.Graph()

    @classmethod
    def build(cls, chunks: list[KBChunk]) -> "KnowledgeGraph":
        g = nx.Graph()

        for mod in ERP_MODULES + ("other",):
            g.add_node(f"MOD::{mod}", kind="module", label=mod)
        for mod, note_id in MODULE_NOTE_IDS.items():
            g.add_node(note_id, kind="module_note", parent_id=note_id, module=mod)
            g.add_edge(note_id, f"MOD::{mod}", rel="DOCUMENTS")

        # Count concept document frequency so ubiquitous words don't become noisy hubs
        concept_df: dict[str, int] = {}
        chunk_concepts: dict[str, list[str]] = {}
        for ch in chunks:
            c_list = extract_concepts(ch.text)
            chunk_concepts[ch.chunk_id] = c_list
            for c in c_list:
                concept_df[c] = concept_df.get(c, 0) + 1

        max_df = max(2, int(len(chunks) * 0.35))

        for ch in chunks:
            # Skip full module note text for concept links; link granular bullets/paragraphs & tickets
            if ch.source_type == "module_note" and not ch.is_bullet_chunk:
                continue

            node_kind = "ticket" if ch.source_type == "ticket" else "note_chunk"
            g.add_node(
                ch.chunk_id,
                kind=node_kind,
                parent_id=ch.parent_id,
                module=ch.module,
                requires_developer=ch.requires_developer,
            )
            g.add_edge(ch.chunk_id, f"MOD::{ch.module}", rel="IN_MODULE")
            if ch.source_type == "module_note":
                g.add_edge(ch.chunk_id, ch.parent_id, rel="PART_OF")

            for code in ch.error_codes:
                code_node = f"ERR::{code}"
                g.add_node(code_node, kind="error_code", code=code)
                g.add_edge(ch.chunk_id, code_node, rel="HAS_ERROR")
                prefix = code.split("-", 1)[0]
                pref_node = f"PREFIX::{prefix}"
                g.add_node(pref_node, kind="error_prefix", prefix=prefix)
                g.add_edge(code_node, pref_node, rel="HAS_PREFIX")

            for key in ch.config_keys + ch.technical_ids:
                key_node = f"TECH::{key}"
                g.add_node(key_node, kind="tech_key", key=key)
                g.add_edge(ch.chunk_id, key_node, rel="USES_TECH_KEY")

            for c in chunk_concepts.get(ch.chunk_id, []):
                if concept_df.get(c, 0) <= max_df:
                    c_node = f"CONCEPT::{c}"
                    g.add_node(c_node, kind="concept", term=c)
                    g.add_edge(ch.chunk_id, c_node, rel="MENTIONS")

        return cls(g)

    def save(self, path: Path) -> None:
        data = json_graph.node_link_data(self.graph, edges="edges")
        path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "KnowledgeGraph":
        data = json.loads(path.read_text(encoding="utf-8"))
        g = json_graph.node_link_graph(data, edges="edges")
        return cls(g)

    def query(self, query_text: str, top_k: int = 10) -> tuple[dict[str, float], list[str], list[str]]:
        """Query the graph for matching parent KB IDs, returning scores, unseen error codes, and paths."""
        error_codes = extract_error_codes(query_text)
        concepts = extract_concepts(query_text)

        parent_scores: dict[str, float] = {}
        paths: list[str] = []
        unseen_codes: list[str] = []

        def _add_score(node_id: str, delta: float, path_str: str) -> None:
            meta = self.graph.nodes[node_id]
            pid = meta.get("parent_id", node_id)
            parent_scores[pid] = parent_scores.get(pid, 0.0) + delta
            if len(paths) < 12 and path_str not in paths:
                paths.append(path_str)

        # 1. Exact error-code and prefix traversal
        for code in error_codes:
            code_node = f"ERR::{code}"
            if code_node in self.graph:
                for nbr in self.graph.neighbors(code_node):
                    kind = self.graph.nodes[nbr].get("kind")
                    if kind in ("ticket", "note_chunk"):
                        _add_score(nbr, 5.0, f"Query --[HAS_ERROR]--> {code} --> {nbr}")
                        # 2-hop: follow shared tech keys to related tickets
                        for nbr2 in self.graph.neighbors(nbr):
                            if self.graph.nodes[nbr2].get("kind") == "tech_key":
                                for nbr3 in self.graph.neighbors(nbr2):
                                    if nbr3 != nbr and self.graph.nodes[nbr3].get("kind") in ("ticket", "note_chunk"):
                                        _add_score(nbr3, 1.0, f"{nbr} --[{nbr2}]--> {nbr3}")
            else:
                unseen_codes.append(code)
                prefix = code.split("-", 1)[0]
                pref_node = f"PREFIX::{prefix}"
                if pref_node in self.graph:
                    # Light prefix signal to module note only, not false ticket citations
                    mod_map = {"FIN": "MOD-FINANCE", "INV": "MOD-INVENTORY", "SAL": "MOD-SALES", "PRC": "MOD-PROCUREMENT", "HR": "MOD-HR_PAYROLL"}
                    if prefix in mod_map:
                        parent_scores[mod_map[prefix]] = parent_scores.get(mod_map[prefix], 0.0) + 0.3

        # 2. Concept traversal (weighted by inverse degree so rare concepts & bigrams dominate)
        for c in concepts:
            c_node = f"CONCEPT::{c}"
            if c_node not in self.graph:
                continue
            deg = self.graph.degree(c_node)
            if deg == 0:
                continue
            is_bigram = "_" in c
            weight = (2.2 if is_bigram else 1.0) / (1.0 + 0.4 * (deg - 1))
            for nbr in self.graph.neighbors(c_node):
                if self.graph.nodes[nbr].get("kind") in ("ticket", "note_chunk"):
                    _add_score(nbr, weight, f"Concept({c}) --> {nbr}")

        # Keep top entries sorted deterministically
        sorted_items = sorted(parent_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return dict(sorted_items), unseen_codes, paths
