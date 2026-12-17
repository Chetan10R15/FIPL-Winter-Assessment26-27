"""Hybrid + GraphRAG retriever with BM25, TF-IDF (word+char), LSA semantic similarity, and RRF fusion."""

from __future__ import annotations

import json
import math
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .graph import KnowledgeGraph, STOPWORDS, normalize_token
from .kb_loader import KBChunk, extract_error_codes, load_full_kb


def tokenize_bm25(text: str) -> list[str]:
    """Tokenize and normalize text for BM25 with domain synonym folding."""
    raw = re.findall(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*", text.lower())
    out: list[str] = []
    for tok in raw:
        if len(tok) < 2:
            continue
        nt = normalize_token(tok)
        if nt not in STOPWORDS:
            out.append(nt)
    return out


class BM25Index:
    """Lightweight Okapi BM25 implementation."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(docs)
        self.doc_lens = [len(d) for d in docs]
        self.avgdl = sum(self.doc_lens) / max(1, self.n_docs)
        self.doc_freqs: list[dict[str, int]] = []
        self.idf: dict[str, float] = {}

        df: dict[str, int] = {}
        for doc in docs:
            tf: dict[str, int] = {}
            for w in doc:
                tf[w] = tf.get(w, 0) + 1
            self.doc_freqs.append(tf)
            for w in tf:
                df[w] = df.get(w, 0) + 1

        for w, freq in df.items():
            self.idf[w] = math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))

    def score_all(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float64)
        if not query_tokens or self.n_docs == 0:
            return scores
        for i, tf_map in enumerate(self.doc_freqs):
            dl = self.doc_lens[i]
            if dl == 0:
                continue
            denom_base = self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
            s = 0.0
            for q in query_tokens:
                if q not in tf_map:
                    continue
                tf = tf_map[q]
                s += self.idf.get(q, 0.0) * (tf * (self.k1 + 1.0)) / (tf + denom_base)
            scores[i] = s
        return scores


@dataclass
class RetrievalCandidate:
    """A ranked KB parent source (past ticket or module note) with component scores."""

    id: str
    source_type: str  # "ticket" or "module_note"
    module: str
    score: float
    bm25_score: float
    tfidf_score: float
    lsa_score: float
    graph_score: float
    overlap_ratio: float
    matched_terms: list[str]
    exact_error_match: bool
    chunk: KBChunk  # best matching chunk (or parent ticket chunk)


@dataclass
class RetrievalResult:
    """Complete retrieval output including grounding decision and debug metadata."""

    candidates: list[RetrievalCandidate]
    grounded_candidates: list[RetrievalCandidate]
    unseen_error_codes: list[str]
    graph_paths: list[str]
    is_grounded: bool
    debug: dict = field(default_factory=dict)


def split_subqueries(text: str) -> list[str]:
    """Split multi-issue tickets into full query + individual sentence/clause sub-queries."""
    queries = [text.strip()]
    parts = [p.strip() for p in re.split(r"[.!?\n;]+", text) if len(p.strip()) >= 12]
    if len(parts) > 1:
        queries.extend(parts[:4])
    return queries


class HybridRetriever:
    """Hybrid BM25 + Word/Char TF-IDF + LSA + GraphRAG retriever with RRF fusion."""

    def __init__(
        self,
        chunks: list[KBChunk],
        graph: KnowledgeGraph,
        bm25: BM25Index,
        word_vec: TfidfVectorizer,
        char_vec: TfidfVectorizer,
        word_mat,
        char_mat,
        svd: TruncatedSVD,
        lsa_mat: np.ndarray,
    ) -> None:
        self.chunks = chunks
        self.graph = graph
        self.bm25 = bm25
        self.word_vec = word_vec
        self.char_vec = char_vec
        self.word_mat = word_mat
        self.char_mat = char_mat
        self.svd = svd
        self.lsa_mat = lsa_mat

        self.parent_map: dict[str, KBChunk] = {}
        for ch in chunks:
            if not ch.is_bullet_chunk:
                self.parent_map[ch.parent_id] = ch

        self.all_known_error_codes: set[str] = set()
        for ch in chunks:
            self.all_known_error_codes.update(ch.error_codes)

        self.chunk_tokens: list[set[str]] = [set(tokenize_bm25(ch.text)) for ch in chunks]

    @classmethod
    def build_and_save(
        cls,
        modules_dir: Path,
        past_tickets_path: Path,
        index_dir: Path,
    ) -> "HybridRetriever":
        index_dir.mkdir(parents=True, exist_ok=True)
        chunks = load_full_kb(modules_dir, past_tickets_path)
        graph = KnowledgeGraph.build(chunks)
        graph.save(index_dir / "knowledge_graph.json")

        # Save clean KB chunks JSON for transparency & reproducibility
        kb_json = [ch.__dict__ for ch in chunks]
        (index_dir / "kb_store.json").write_text(
            json.dumps(kb_json, indent=2, sort_keys=True), encoding="utf-8"
        )

        # Build normalized corpus for BM25 and vectorizers
        norm_texts = [" ".join(tokenize_bm25(ch.text)) for ch in chunks]
        bm25_docs = [tokenize_bm25(ch.text) for ch in chunks]
        bm25 = BM25Index(bm25_docs)

        word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        word_mat = word_vec.fit_transform(norm_texts)

        char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)
        char_mat = char_vec.fit_transform([ch.text.lower() for ch in chunks])

        n_comp = min(64, max(2, word_mat.shape[1] - 1), len(chunks) - 1)
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        lsa_raw = svd.fit_transform(word_mat)
        norms = np.linalg.norm(lsa_raw, axis=1, keepdims=True)
        lsa_mat = np.divide(lsa_raw, np.maximum(norms, 1e-12))

        retriever = cls(
            chunks=chunks,
            graph=graph,
            bm25=bm25,
            word_vec=word_vec,
            char_vec=char_vec,
            word_mat=word_mat,
            char_mat=char_mat,
            svd=svd,
            lsa_mat=lsa_mat,
        )

        with open(index_dir / "retriever_artifacts.pkl", "wb") as f:
            pickle.dump(
                {
                    "bm25": bm25,
                    "word_vec": word_vec,
                    "char_vec": char_vec,
                    "word_mat": word_mat,
                    "char_mat": char_mat,
                    "svd": svd,
                    "lsa_mat": lsa_mat,
                },
                f,
            )

        return retriever

    @classmethod
    def load(cls, index_dir: Path) -> "HybridRetriever":
        kb_data = json.loads((index_dir / "kb_store.json").read_text(encoding="utf-8"))
        chunks = [KBChunk(**row) for row in kb_data]
        graph = KnowledgeGraph.load(index_dir / "knowledge_graph.json")
        with open(index_dir / "retriever_artifacts.pkl", "rb") as f:
            art = pickle.load(f)
        return cls(
            chunks=chunks,
            graph=graph,
            bm25=art["bm25"],
            word_vec=art["word_vec"],
            char_vec=art["char_vec"],
            word_mat=art["word_mat"],
            char_mat=art["char_mat"],
            svd=art["svd"],
            lsa_mat=art["lsa_mat"],
        )

    def _score_single_query(self, query_text: str) -> dict[str, dict]:
        q_tokens = tokenize_bm25(query_text)
        q_norm = " ".join(q_tokens)
        q_codes = set(extract_error_codes(query_text))

        bm25_scores = self.bm25.score_all(q_tokens)
        w_sim = cosine_similarity(self.word_vec.transform([q_norm]), self.word_mat)[0]
        c_sim = cosine_similarity(self.char_vec.transform([query_text.lower()]), self.char_mat)[0]
        tfidf_scores = 0.65 * w_sim + 0.35 * c_sim

        q_lsa_raw = self.svd.transform(self.word_vec.transform([q_norm]))
        q_lsa_norm = q_lsa_raw / max(float(np.linalg.norm(q_lsa_raw)), 1e-12)
        lsa_scores = (self.lsa_mat @ q_lsa_norm[0]).astype(np.float64)

        graph_scores, unseen_codes, graph_paths = self.graph.query(query_text, top_k=15)

        # Aggregate chunk scores to parent_id (taking max chunk per parent so bullets lift MOD-*)
        parent_agg: dict[str, dict] = {}
        q_token_set = set(q_tokens)

        for idx, ch in enumerate(self.chunks):
            # Prefer granular bullet/paragraph chunks over huge full module notes for precision
            if ch.source_type == "module_note" and not ch.is_bullet_chunk:
                continue

            pid = ch.parent_id
            b_val = float(bm25_scores[idx])
            t_val = float(tfidf_scores[idx])
            l_val = float(max(0.0, lsa_scores[idx]))
            g_val = float(graph_scores.get(pid, 0.0))

            exact_err = bool(q_codes & set(ch.error_codes))
            overlap_tokens = sorted(q_token_set & self.chunk_tokens[idx])
            overlap_ratio = len(overlap_tokens) / max(1, len(q_token_set))

            # Penalize ticket if query has an explicit unseen error code and candidate has a DIFFERENT error code
            err_mismatch = bool(unseen_codes) and bool(ch.error_codes) and not exact_err

            combined_raw = (
                0.35 * min(1.0, b_val / 8.0)
                + 0.35 * t_val
                + 0.15 * l_val
                + 0.15 * min(1.0, g_val / 4.0)
                + (0.55 if exact_err else 0.0)
                - (0.45 if err_mismatch else 0.0)
            )

            prev = parent_agg.get(pid)
            if prev is None or combined_raw > prev["combined_raw"]:
                parent_agg[pid] = {
                    "id": pid,
                    "source_type": ch.source_type,
                    "module": ch.module,
                    "bm25": b_val,
                    "tfidf": t_val,
                    "lsa": l_val,
                    "graph": g_val,
                    "overlap_ratio": overlap_ratio,
                    "matched_terms": overlap_tokens,
                    "exact_err": exact_err,
                    "err_mismatch": err_mismatch,
                    "combined_raw": combined_raw,
                    "chunk": ch,
                }

        return {
            "parents": parent_agg,
            "unseen_codes": unseen_codes,
            "graph_paths": graph_paths,
        }

    def retrieve(self, query_text: str, top_k: int = 5) -> RetrievalResult:
        """Retrieve ranked KB sources using multi-query RRF + grounding verification."""
        subqueries = split_subqueries(query_text)
        sub_results = [self._score_single_query(sq) for sq in subqueries]

        full_res = sub_results[0]
        unseen_codes = full_res["unseen_codes"]
        graph_paths = full_res["graph_paths"]

        # RRF across full query rankings (BM25, TF-IDF, LSA, Graph) + best sub-query match
        all_pids = set(full_res["parents"].keys())
        for sr in sub_results[1:]:
            all_pids.update(sr["parents"].keys())

        k_rrf = 30.0
        bm25_rank = {
            pid: r + 1
            for r, (pid, _) in enumerate(
                sorted(full_res["parents"].items(), key=lambda kv: -kv[1]["bm25"])
            )
        }
        tfidf_rank = {
            pid: r + 1
            for r, (pid, _) in enumerate(
                sorted(full_res["parents"].items(), key=lambda kv: -kv[1]["tfidf"])
            )
        }
        lsa_rank = {
            pid: r + 1
            for r, (pid, _) in enumerate(
                sorted(full_res["parents"].items(), key=lambda kv: -kv[1]["lsa"])
            )
        }
        graph_rank = {
            pid: r + 1
            for r, (pid, _) in enumerate(
                sorted(full_res["parents"].items(), key=lambda kv: -kv[1]["graph"])
            )
        }

        candidates: list[RetrievalCandidate] = []
        for pid in all_pids:
            # Pick strongest sub-query match (helps compound tickets!)
            best_rec = full_res["parents"].get(pid)
            best_sub_boost = 0.0
            for sr in sub_results[1:]:
                cand_sr = sr["parents"].get(pid)
                if cand_sr is not None:
                    if cand_sr["combined_raw"] > best_sub_boost:
                        best_sub_boost = cand_sr["combined_raw"]
                    if best_rec is None or cand_sr["combined_raw"] > best_rec["combined_raw"]:
                        best_rec = cand_sr

            if best_rec is None:
                continue

            rrf = (
                1.0 / (k_rrf + bm25_rank.get(pid, 999))
                + 1.0 / (k_rrf + tfidf_rank.get(pid, 999))
                + 1.0 / (k_rrf + lsa_rank.get(pid, 999))
                + 1.0 / (k_rrf + graph_rank.get(pid, 999))
            )
            # Normalized fusion score in [0, 1]
            fusion_score = (
                0.55 * max(0.0, best_rec["combined_raw"])
                + 0.30 * min(1.0, rrf * 10.0)
                + 0.15 * max(0.0, best_sub_boost)
            )
            if best_rec["exact_err"]:
                fusion_score = max(fusion_score, 0.90)
            if best_rec["err_mismatch"]:
                fusion_score *= 0.35

            fusion_score = round(min(1.0, max(0.0, fusion_score)), 4)

            candidates.append(
                RetrievalCandidate(
                    id=pid,
                    source_type=best_rec["source_type"],
                    module=best_rec["module"],
                    score=fusion_score,
                    bm25_score=round(best_rec["bm25"], 4),
                    tfidf_score=round(best_rec["tfidf"], 4),
                    lsa_score=round(best_rec["lsa"], 4),
                    graph_score=round(best_rec["graph"], 4),
                    overlap_ratio=round(best_rec["overlap_ratio"], 4),
                    matched_terms=best_rec["matched_terms"],
                    exact_error_match=best_rec["exact_err"],
                    chunk=best_rec["chunk"],
                )
            )

        candidates.sort(key=lambda c: (-c.score, c.id))
        top_candidates = candidates[:top_k]

        # Grounding verification: filter out weak / coincidental matches
        grounded: list[RetrievalCandidate] = []
        top_score = top_candidates[0].score if top_candidates else 0.0
        for c in top_candidates:
            if c.exact_error_match:
                grounded.append(c)
                continue
            # If the ticket contains an explicit error code not in the KB, avoid false matches
            if unseen_codes and c.tfidf_score < 0.30:
                continue
            # Require substantive lexical + semantic + graph evidence (not 1-2 generic ERP words)
            strong_lexical = c.tfidf_score >= 0.23 and (c.graph_score >= 2.5 or c.bm25_score >= 12.0)
            strong_concept = (
                len(c.matched_terms) >= 4
                and c.bm25_score >= 13.0
                and (c.graph_score >= 4.0 or c.bm25_score >= 15.0)
            )
            if not (strong_lexical or strong_concept):
                continue
            # Avoid keeping weak trailing cross-module noise far below the top hit
            if (
                grounded
                and c.score < max(0.68, top_score * 0.72)
                and c.tfidf_score < 0.25
                and c.bm25_score < 16.0
            ):
                continue
            grounded.append(c)

        is_grounded = len(grounded) > 0
        return RetrievalResult(
            candidates=top_candidates,
            grounded_candidates=grounded,
            unseen_error_codes=unseen_codes,
            graph_paths=graph_paths,
            is_grounded=is_grounded,
            debug={
                "subqueries": subqueries,
                "unseen_error_codes": unseen_codes,
                "graph_paths": graph_paths[:8],
                "top_scores": [
                    {
                        "id": c.id,
                        "score": c.score,
                        "bm25": c.bm25_score,
                        "tfidf": c.tfidf_score,
                        "graph": c.graph_score,
                        "matched": c.matched_terms,
                    }
                    for c in top_candidates
                ],
            },
        )
