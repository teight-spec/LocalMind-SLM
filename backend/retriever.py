"""Local hybrid retriever combining BM25 and character/word N-gram TF-IDF cosine."""

from __future__ import annotations

import math
import re
import threading
from collections import Counter
from dataclasses import dataclass
from typing import Any


RUN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]+")


def tokenize_hybrid(text: str) -> list[str]:
    """Produce unigrams + contiguous-run Chinese bigrams (never crossing punctuation)."""
    tokens: list[str] = []
    for run in RUN_RE.findall(text.lower()):
        if not ("\u4e00" <= run[0] <= "\u9fff"):
            tokens.append(run)
            continue
        tokens.extend(run)
        tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


@dataclass(frozen=True)
class _IndexSnapshot:
    docs: tuple[dict[str, Any], ...]
    doc_tokens: tuple[list[str], ...]
    doc_tf: tuple[Counter[str], ...]
    df: Counter[str]
    avg_dl: float


class LocalHybridRetriever:
    """Combines BM25 lexical matching with TF-IDF cosine similarity (thread-safe)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._snap = _IndexSnapshot(
            docs=(),
            doc_tokens=(),
            doc_tf=(),
            df=Counter(),
            avg_dl=1.0,
        )

    @property
    def docs(self) -> list[dict[str, Any]]:
        return list(self._snap.docs)

    def index(self, notes: list[dict[str, Any]]) -> None:
        docs = tuple(notes)
        doc_tokens: list[list[str]] = []
        doc_tf: list[Counter[str]] = []
        df: Counter[str] = Counter()

        for note in docs:
            parts = [
                note.get("title", ""),
                note.get("domain", ""),
                " ".join(note.get("tags", [])),
                note.get("content", ""),
            ]
            card = note.get("card")
            if isinstance(card, dict):
                parts.append(card.get("summary", ""))
                parts.extend(card.get("core_arguments", []))
            toks = tokenize_hybrid(" ".join(parts))
            tf = Counter(toks)
            doc_tokens.append(toks)
            doc_tf.append(tf)
            for term in tf:
                df[term] += 1

        total_len = sum(len(t) for t in doc_tokens)
        avg_dl = total_len / max(len(docs), 1)
        snap = _IndexSnapshot(
            docs=docs,
            doc_tokens=tuple(doc_tokens),
            doc_tf=tuple(doc_tf),
            df=df,
            avg_dl=avg_dl,
        )
        with self._lock:
            self._snap = snap

    @staticmethod
    def _idf(snap: _IndexSnapshot, term: str) -> float:
        n = len(snap.docs)
        df = snap.df.get(term, 0)
        return math.log((n - df + 0.5) / (df + 0.5) + 1.0)

    def _bm25_score(
        self,
        snap: _IndexSnapshot,
        q_tokens: list[str],
        doc_idx: int,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> float:
        tf = snap.doc_tf[doc_idx]
        dl = len(snap.doc_tokens[doc_idx]) or 1
        score = 0.0
        for term in set(q_tokens):
            f = tf.get(term, 0)
            if f == 0:
                continue
            idf = self._idf(snap, term)
            denom = f + k1 * (1.0 - b + b * dl / snap.avg_dl)
            score += idf * (f * (k1 + 1.0)) / denom
        return score

    def _cosine_score(
        self, snap: _IndexSnapshot, q_tf: Counter[str], doc_idx: int
    ) -> float:
        d_tf = snap.doc_tf[doc_idx]
        dot = 0.0
        q_norm = 0.0
        d_norm = 0.0

        for term, cnt in q_tf.items():
            w = cnt * self._idf(snap, term)
            q_norm += w * w
            if term in d_tf:
                dw = d_tf[term] * self._idf(snap, term)
                dot += w * dw

        if dot == 0.0 or q_norm == 0.0:
            return 0.0

        for term, cnt in d_tf.items():
            dw = cnt * self._idf(snap, term)
            d_norm += dw * dw

        return dot / (math.sqrt(q_norm) * math.sqrt(max(d_norm, 1e-9)))

    def _explain_matched_terms(
        self,
        snap: _IndexSnapshot,
        q_tf: Counter[str],
        doc_idx: int,
        limit: int = 3,
    ) -> list[str]:
        d_tf = snap.doc_tf[doc_idx]
        overlaps = [term for term in q_tf if term in d_tf]
        if not overlaps:
            return []
        multi_char = [term for term in overlaps if len(term) >= 2]
        pool = multi_char if multi_char else overlaps
        ranked = sorted(
            pool,
            key=lambda term: (self._idf(snap, term) * min(d_tf[term], 3), len(term)),
            reverse=True,
        )
        return ranked[:limit]

    def search(
        self,
        query: str,
        top_k: int = 4,
        exclude_filename: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            snap = self._snap

        if not snap.docs or not query.strip():
            return []

        q_tokens = tokenize_hybrid(query)
        q_tf = Counter(q_tokens)

        candidate_indices = [
            i
            for i, doc in enumerate(snap.docs)
            if not (exclude_filename and doc["filename"] == exclude_filename)
        ]
        if not candidate_indices:
            return []

        raw_bm25 = {i: self._bm25_score(snap, q_tokens, i) for i in candidate_indices}
        max_bm25 = max(max(raw_bm25.values(), default=0.0), 1e-6)

        scored: list[tuple[float, int]] = []
        for i in candidate_indices:
            bm25_norm = raw_bm25[i] / max_bm25
            cos = self._cosine_score(snap, q_tf, i)
            hybrid = 0.55 * bm25_norm + 0.45 * cos
            if hybrid > 0.02:
                scored.append((hybrid, i))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, idx in scored[:top_k]:
            doc = snap.docs[idx]
            snippet = doc["content"][:180].replace("\n", " ").strip()
            results.append(
                {
                    "filename": doc["filename"],
                    "title": doc["title"],
                    "domain": doc["domain"],
                    "tags": doc["tags"],
                    "score": round(score, 3),
                    "snippet": snippet + ("..." if len(doc["content"]) > 180 else ""),
                    "matched_terms": self._explain_matched_terms(snap, q_tf, idx),
                }
            )
        return results
