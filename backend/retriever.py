"""Local hybrid retriever combining BM25 and character/word N-gram TF-IDF cosine."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any


TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")


def tokenize_hybrid(text: str) -> list[str]:
    """Produce unigrams + Chinese bigrams for strong offline ZH/EN retrieval."""
    raw_tokens = TOKEN_RE.findall(text.lower())
    tokens = list(raw_tokens)
    for i in range(len(raw_tokens) - 1):
        a, b = raw_tokens[i], raw_tokens[i + 1]
        if len(a) == 1 and len(b) == 1 and "\u4e00" <= a <= "\u9fff" and "\u4e00" <= b <= "\u9fff":
            tokens.append(a + b)
    return tokens


class LocalHybridRetriever:
    """Combines BM25 lexical matching with TF-IDF cosine similarity."""

    def __init__(self) -> None:
        self.docs: list[dict[str, Any]] = []
        self.doc_tokens: list[list[str]] = []
        self.doc_tf: list[Counter[str]] = []
        self.df: Counter[str] = Counter()
        self.avg_dl: float = 1.0

    def index(self, notes: list[dict[str, Any]]) -> None:
        self.docs = notes
        self.doc_tokens = []
        self.doc_tf = []
        self.df = Counter()

        for note in notes:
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
            self.doc_tokens.append(toks)
            self.doc_tf.append(tf)
            for term in tf:
                self.df[term] += 1

        total_len = sum(len(t) for t in self.doc_tokens)
        self.avg_dl = total_len / max(len(self.docs), 1)

    def _idf(self, term: str) -> float:
        n = len(self.docs)
        df = self.df.get(term, 0)
        return math.log((n - df + 0.5) / (df + 0.5) + 1.0)

    def _bm25_score(self, q_tokens: list[str], doc_idx: int, k1: float = 1.5, b: float = 0.75) -> float:
        tf = self.doc_tf[doc_idx]
        dl = len(self.doc_tokens[doc_idx]) or 1
        score = 0.0
        for term in set(q_tokens):
            f = tf.get(term, 0)
            if f == 0:
                continue
            idf = self._idf(term)
            denom = f + k1 * (1.0 - b + b * dl / self.avg_dl)
            score += idf * (f * (k1 + 1.0)) / denom
        return score

    def _cosine_score(self, q_tf: Counter[str], doc_idx: int) -> float:
        d_tf = self.doc_tf[doc_idx]
        dot = 0.0
        q_norm = 0.0
        d_norm = 0.0

        for term, cnt in q_tf.items():
            w = cnt * self._idf(term)
            q_norm += w * w
            if term in d_tf:
                dw = d_tf[term] * self._idf(term)
                dot += w * dw

        if dot == 0.0 or q_norm == 0.0:
            return 0.0

        for term, cnt in d_tf.items():
            dw = cnt * self._idf(term)
            d_norm += dw * dw

        return dot / (math.sqrt(q_norm) * math.sqrt(max(d_norm, 1e-9)))

    def search(
        self,
        query: str,
        top_k: int = 4,
        exclude_filename: str | None = None,
    ) -> list[dict[str, Any]]:
        if not self.docs or not query.strip():
            return []

        q_tokens = tokenize_hybrid(query)
        q_tf = Counter(q_tokens)

        scored: list[tuple[float, int]] = []
        raw_bm25 = [self._bm25_score(q_tokens, i) for i in range(len(self.docs))]
        max_bm25 = max(raw_bm25) if raw_bm25 else 1.0
        max_bm25 = max(max_bm25, 1e-6)

        for i, doc in enumerate(self.docs):
            if exclude_filename and doc["filename"] == exclude_filename:
                continue
            bm25_norm = raw_bm25[i] / max_bm25
            cos = self._cosine_score(q_tf, i)
            hybrid = 0.55 * bm25_norm + 0.45 * cos
            if hybrid > 0.02:
                scored.append((hybrid, i))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, idx in scored[:top_k]:
            doc = self.docs[idx]
            snippet = doc["content"][:180].replace("\n", " ").strip()
            results.append(
                {
                    "filename": doc["filename"],
                    "title": doc["title"],
                    "domain": doc["domain"],
                    "tags": doc["tags"],
                    "score": round(score, 3),
                    "snippet": snippet + ("..." if len(doc["content"]) > 180 else ""),
                }
            )
        return results
