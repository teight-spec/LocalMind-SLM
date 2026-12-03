"""Lexical and bigram groundedness checks for extracted ReadingCard fields."""

from __future__ import annotations

import re
from typing import Any


PUNCT_RE = re.compile(r"[\s，。！？、；：“”‘’\"'（）()《》【】\[\]\-—·.,!?;:/]+")
ZH_WORD_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")


def normalize_text(text: str) -> str:
    return PUNCT_RE.sub("", text.lower())


def extract_bigrams(text: str) -> set[str]:
    norm = normalize_text(text)
    if len(norm) < 2:
        return {norm} if norm else set()
    return {norm[i : i + 2] for i in range(len(norm) - 1)}


def quote_match_score(quote: str, source_norm: str) -> float:
    q_norm = normalize_text(quote)
    if not q_norm:
        return 0.0
    if q_norm in source_norm:
        return 1.0
    q_bg = extract_bigrams(q_norm)
    s_bg = extract_bigrams(source_norm)
    if not q_bg:
        return 0.0
    return len(q_bg & s_bg) / len(q_bg)


def evaluate_faithfulness(source_text: str, card: dict[str, Any]) -> dict[str, Any]:
    """Evaluate how faithfully an extracted ReadingCard is grounded in source_text."""
    source_norm = normalize_text(source_text)
    source_bg = extract_bigrams(source_text)

    # 1. Quote grounding
    quotes = card.get("key_quotes") or []
    quote_scores: list[dict[str, Any]] = []
    for q in quotes:
        sc = quote_match_score(str(q), source_norm)
        quote_scores.append(
            {
                "quote": str(q),
                "score": round(sc, 3),
                "grounded": sc >= 0.72,
            }
        )
    quote_grounding_rate = (
        sum(1 for x in quote_scores if x["grounded"]) / len(quote_scores)
        if quote_scores
        else 0.0
    )

    # 2. Claim lexical groundedness (summary + core_arguments)
    claims: list[str] = []
    if card.get("summary"):
        claims.append(str(card["summary"]))
    for arg in card.get("core_arguments") or []:
        claims.append(str(arg))

    claim_overlaps: list[float] = []
    for c in claims:
        c_bg = extract_bigrams(c)
        if not c_bg:
            continue
        overlap = len(c_bg & source_bg) / len(c_bg)
        claim_overlaps.append(overlap)

    avg_claim_overlap = (
        sum(claim_overlaps) / len(claim_overlaps) if claim_overlaps else 0.0
    )
    # Normalize overlap (paraphrased Chinese summaries naturally score 0.28–0.65)
    claim_groundedness = min(1.0, avg_claim_overlap / 0.45)

    overall = round(0.6 * quote_grounding_rate + 0.4 * claim_groundedness, 3)
    if overall >= 0.85 and quote_grounding_rate >= 0.8:
        grade = "A"
    elif overall >= 0.65:
        grade = "B"
    else:
        grade = "C"

    return {
        "quote_grounding_rate": round(quote_grounding_rate, 3),
        "claim_groundedness": round(claim_groundedness, 3),
        "overall_faithfulness": overall,
        "grade": grade,
        "quote_details": quote_scores,
    }
