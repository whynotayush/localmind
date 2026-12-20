# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Keyword retrieval using SQLite FTS5 BM25 with a pure-Python BM25 fallback."""

from __future__ import annotations

import math
import re
import sqlite3
import time
from dataclasses import dataclass
from typing import Any

from localmind.database.connection import DatabaseManager
from localmind.database.repositories import ChunkRecord, Repository

_PHRASE_RE = re.compile(r'"([^"]+)"')
_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9_.-]+")
_SIMPLE_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(slots=True)
class KeywordHit:
    """Single hit returned from keyword BM25 search."""

    chunk_id: str
    document_id: str
    collection_id: str
    score: float
    rank: int
    matched_via: str


def normalize_keyword_query(query: str) -> tuple[list[str], list[str], list[str]]:
    """Extract quoted phrases, identifier tokens, and normalized search terms."""
    phrases = [m.strip() for m in _PHRASE_RE.findall(query) if m.strip()]
    remainder = _PHRASE_RE.sub(" ", query)

    identifiers: list[str] = []
    terms: list[str] = []
    seen_terms: set[str] = set()

    for raw in _IDENTIFIER_RE.findall(remainder):
        cleaned = raw.strip(".-_")
        if not cleaned:
            continue
        if any(sep in cleaned for sep in ("_", "-", ".")) or any(ch.isdigit() for ch in cleaned):
            identifiers.append(cleaned)
        for sub in _SIMPLE_TOKEN_RE.findall(cleaned.lower()):
            if sub and sub not in seen_terms:
                seen_terms.add(sub)
                terms.append(sub)

    for phrase in phrases:
        for sub in _SIMPLE_TOKEN_RE.findall(phrase.lower()):
            if sub and sub not in seen_terms:
                seen_terms.add(sub)
                terms.append(sub)

    return phrases, identifiers, terms


def build_fts5_match_expressions(query: str) -> tuple[str | None, str | None]:
    """Build safe (strict_expr, relaxed_expr) FTS5 MATCH queries without syntax errors."""
    phrases, identifiers, terms = normalize_keyword_query(query)
    if not phrases and not terms and not identifiers:
        return None, None

    strict_parts: list[str] = []
    relaxed_parts: list[str] = []

    for phrase in phrases:
        safe = phrase.replace('"', "")
        if safe:
            expr = f'"{safe}"'
            strict_parts.append(expr)
            relaxed_parts.append(expr)

    for ident in identifiers:
        safe = ident.replace('"', "")
        if safe:
            expr = f'"{safe}"'
            relaxed_parts.append(expr)

    for term in terms:
        safe = term.replace('"', "")
        if safe:
            expr = f'"{safe}"'
            strict_parts.append(expr)
            relaxed_parts.append(expr)

    strict_expr = " AND ".join(strict_parts) if strict_parts else None
    relaxed_expr = " OR ".join(dict.fromkeys(relaxed_parts)) if relaxed_parts else None
    return strict_expr, relaxed_expr


class KeywordSearchEngine:
    """Keyword search supporting SQLite FTS5 BM25 and an explicit Python BM25 fallback."""

    def __init__(
        self,
        db: DatabaseManager,
        repo: Repository,
        *,
        force_fallback: bool = False,
    ) -> None:
        self.db = db
        self.repo = repo
        self.force_fallback = force_fallback

    @property
    def using_fts5(self) -> bool:
        return not self.force_fallback and self.db.check_fts5_available()

    def search(
        self,
        query: str,
        *,
        top_k: int,
        collection_id: str | None = None,
        document_ids: list[str] | None = None,
        file_types: list[str] | None = None,
    ) -> tuple[list[KeywordHit], dict[str, Any]]:
        t0 = time.perf_counter()
        if top_k <= 0 or not query.strip():
            return [], {
                "engine": "fts5_bm25" if self.using_fts5 else "python_bm25_fallback",
                "latency_ms": 0.0,
                "candidate_count": 0,
            }

        if self.using_fts5:
            try:
                hits = self._search_fts5(
                    query,
                    top_k=top_k,
                    collection_id=collection_id,
                    document_ids=document_ids,
                    file_types=file_types,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return hits, {
                    "engine": "fts5_bm25",
                    "latency_ms": round(elapsed_ms, 3),
                    "candidate_count": len(hits),
                }
            except sqlite3.Error:
                # Fall back cleanly if FTS5 query encounters edge-case error
                pass

        hits = self._search_python_bm25(
            query,
            top_k=top_k,
            collection_id=collection_id,
            document_ids=document_ids,
            file_types=file_types,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return hits, {
            "engine": "python_bm25_fallback",
            "latency_ms": round(elapsed_ms, 3),
            "candidate_count": len(hits),
        }

    def _search_fts5(
        self,
        query: str,
        *,
        top_k: int,
        collection_id: str | None,
        document_ids: list[str] | None,
        file_types: list[str] | None,
    ) -> list[KeywordHit]:
        strict_expr, relaxed_expr = build_fts5_match_expressions(query)
        if not strict_expr and not relaxed_expr:
            return []

        phrases, identifiers, _ = normalize_keyword_query(query)
        collected: dict[str, tuple[float, str, str, str]] = {}

        def run_query(match_expr: str, mode: str) -> None:
            clauses = ["chunks_fts MATCH ?", "d.status = 'indexed'"]
            params: list[Any] = [match_expr]
            if collection_id:
                clauses.append("c.collection_id = ?")
                params.append(collection_id)
            if document_ids:
                placeholders = ",".join("?" for _ in document_ids)
                clauses.append(f"c.document_id IN ({placeholders})")
                params.extend(document_ids)
            if file_types:
                placeholders = ",".join("?" for _ in file_types)
                clauses.append(f"d.file_type IN ({placeholders})")
                params.extend(file_types)

            params.append(top_k * 2)
            sql = f"""
                SELECT
                    chunks_fts.chunk_id,
                    c.document_id,
                    c.collection_id,
                    c.text,
                    -bm25(chunks_fts, 1.5, 1.2, 1.0) AS bm25_score
                FROM chunks_fts
                JOIN chunks c ON c.id = chunks_fts.chunk_id
                JOIN documents d ON d.id = c.document_id
                WHERE {" AND ".join(clauses)}
                ORDER BY bm25(chunks_fts, 1.5, 1.2, 1.0) ASC
                LIMIT ?;
            """  # noqa: S608  # nosec B608
            with self.db.session() as conn:
                rows = conn.execute(sql, params).fetchall()
                for row in rows:
                    cid = str(row["chunk_id"])
                    score = float(row["bm25_score"])
                    text_lower = str(row["text"]).lower()
                    if mode == "fts5_strict":
                        score += 1.0
                    # Exact phrase & identifier boosts
                    for ph in phrases:
                        if ph.lower() in text_lower:
                            score += 2.0
                    for ident in identifiers:
                        if ident.lower() in text_lower:
                            score += 1.5
                    existing = collected.get(cid)
                    if existing is None or score > existing[0]:
                        collected[cid] = (
                            score,
                            str(row["document_id"]),
                            str(row["collection_id"]),
                            mode,
                        )

        if strict_expr:
            run_query(strict_expr, "fts5_strict")
        if len(collected) < top_k and relaxed_expr and relaxed_expr != strict_expr:
            run_query(relaxed_expr, "fts5_relaxed")

        ranked = sorted(collected.items(), key=lambda kv: (-kv[1][0], kv[0]))[:top_k]
        return [
            KeywordHit(
                chunk_id=cid,
                document_id=doc_id,
                collection_id=coll_id,
                score=float(score),
                rank=rank,
                matched_via=mode,
            )
            for rank, (cid, (score, doc_id, coll_id, mode)) in enumerate(ranked, start=1)
        ]

    def _search_python_bm25(
        self,
        query: str,
        *,
        top_k: int,
        collection_id: str | None,
        document_ids: list[str] | None,
        file_types: list[str] | None,
    ) -> list[KeywordHit]:
        chunks = self.repo.list_all_chunks(
            collection_id=collection_id,
            document_ids=document_ids,
            file_types=file_types,
        )
        if not chunks:
            return []

        phrases, identifiers, terms = normalize_keyword_query(query)
        if not terms and not phrases and not identifiers:
            return []

        return _score_chunks_okapi_bm25(
            chunks,
            terms=terms,
            phrases=phrases,
            identifiers=identifiers,
            top_k=top_k,
        )


def _score_chunks_okapi_bm25(
    chunks: list[ChunkRecord],
    *,
    terms: list[str],
    phrases: list[str],
    identifiers: list[str],
    top_k: int,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[KeywordHit]:
    n_docs = len(chunks)
    doc_tokens: list[list[str]] = []
    doc_tf: list[dict[str, int]] = []
    df: dict[str, int] = {}

    for chunk in chunks:
        combined = f"{chunk.filename} {chunk.section_heading or ''} {chunk.text}".lower()
        toks = _SIMPLE_TOKEN_RE.findall(combined)
        doc_tokens.append(toks)
        tf_map: dict[str, int] = {}
        for tok in toks:
            tf_map[tok] = tf_map.get(tok, 0) + 1
        doc_tf.append(tf_map)
        for tok in tf_map:
            if tok in terms:
                df[tok] = df.get(tok, 0) + 1

    avgdl = sum(len(t) for t in doc_tokens) / max(n_docs, 1)
    scored: list[tuple[float, ChunkRecord]] = []

    for idx, chunk in enumerate(chunks):
        dl = len(doc_tokens[idx])
        tf_map = doc_tf[idx]
        score = 0.0
        for term in terms:
            freq = tf_map.get(term, 0)
            if freq == 0:
                continue
            doc_freq = df.get(term, 0)
            idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(avgdl, 1.0)))
            score += idf * ((freq * (k1 + 1.0)) / max(denom, 1e-9))

        lower_text = chunk.text.lower()
        for phrase in phrases:
            if phrase.lower() in lower_text:
                score += 2.5
        for ident in identifiers:
            if ident.lower() in lower_text or ident.lower() in chunk.filename.lower():
                score += 1.5

        if score > 0.0:
            scored.append((score, chunk))

    scored.sort(key=lambda item: (-item[0], item[1].id))
    return [
        KeywordHit(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            collection_id=chunk.collection_id,
            score=float(score),
            rank=rank,
            matched_via="python_bm25_fallback",
        )
        for rank, (score, chunk) in enumerate(scored[:top_k], start=1)
    ]
