"""Build DPO preference pairs (prompt, chosen, rejected) from benchmark failures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.evaluator import evaluate_faithfulness

REPORT_PATH = ROOT / "eval_results" / "benchmark_report.json"
VALID_PATH = ROOT / "data" / "valid.jsonl"
TEST_PATH = ROOT / "data" / "test.jsonl"
OUT_PATH = ROOT / "data" / "dpo_pairs.jsonl"


def _try_parse_json_dict(raw: str) -> dict[str, Any] | None:
    if not raw:
        return None
    try:
        obj = json.loads(raw)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def _index_source_by_title(source_rows: list[dict[str, Any]]) -> dict[str, tuple[str, str]]:
    indexed: dict[str, tuple[str, str]] = {}
    for row in source_rows:
        messages = row.get("messages") or []
        if len(messages) < 3:
            continue
        prompt = messages[1].get("content", "")
        gold_str = messages[2].get("content", "")
        gold_obj = _try_parse_json_dict(gold_str)
        title = str(gold_obj.get("title") or "").strip() if gold_obj else ""
        if title:
            indexed[title] = (prompt, gold_str)
    return indexed


def _mine_base_failure(
    prompt: str,
    gold_str: str,
    base_case: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not base_case or base_case.get("schema_valid"):
        return None
    rejected = str(base_case.get("raw_output") or "").strip()
    if not rejected:
        return None
    return {
        "source": "base_schema_failure",
        "case_id": base_case["id"],
        "reason": "Raw JSON / Pydantic Schema violation (markdown fence or array wrapper)",
        "prompt": prompt,
        "chosen": gold_str,
        "rejected": rejected,
    }


def _mine_lora_negative(
    prompt: str,
    gold_str: str,
    ft_case: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not ft_case:
        return None
    raw_full = str(ft_case.get("raw_output") or "").strip()
    if not raw_full:
        return None

    reasons: list[str] = []
    if not ft_case.get("domain_match"):
        reasons.append(f"Domain mismatch (expected {ft_case.get('gold_domain')})")

    parsed = _try_parse_json_dict(raw_full)
    if parsed is not None:
        faith = evaluate_faithfulness(prompt, parsed)
        if faith["overall_faithfulness"] < 0.8:
            reasons.append(f"Low faithfulness ({faith['overall_faithfulness']})")

    if not reasons:
        return None
    return {
        "source": "lora_hard_negative",
        "case_id": ft_case["id"],
        "reason": "; ".join(reasons),
        "prompt": prompt,
        "chosen": gold_str,
        "rejected": raw_full,
    }


def mine_dpo_pairs(
    report: dict[str, Any],
    source_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    source_by_title = _index_source_by_title(source_rows)
    base_by_title = {
        str(c.get("gold_title") or "").strip(): c for c in report.get("base_cases", [])
    }
    ft_by_title = {
        str(c.get("gold_title") or "").strip(): c for c in report.get("finetuned_cases", [])
    }

    matched_titles = [
        title
        for title in source_by_title
        if title in base_by_title or title in ft_by_title
    ]
    if not matched_titles:
        raise ValueError(
            "Eval report cases do not match any titles in --source-split; "
            "run eval_benchmark on the matching split first to avoid cross-split mispairing."
        )

    pairs: list[dict[str, Any]] = []
    for title in matched_titles:
        prompt, gold_str = source_by_title[title]
        base_pair = _mine_base_failure(prompt, gold_str, base_by_title.get(title))
        if base_pair is not None:
            pairs.append(base_pair)
        lora_pair = _mine_lora_negative(prompt, gold_str, ft_by_title.get(title))
        if lora_pair is not None:
            pairs.append(lora_pair)
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mine DPO preference pairs from non-test validation/benchmark failures."
    )
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument("--source-split", type=Path, default=VALID_PATH)
    parser.add_argument(
        "--allow-test-split",
        action="store_true",
        help="Explicitly allow mining from held-out test.jsonl for diagnostic analysis only (never train on it).",
    )
    args = parser.parse_args()

    if not args.report.exists():
        print("No eval report found. Run eval_benchmark.py first.")
        return

    split_path = args.source_split
    if split_path.resolve() == TEST_PATH.resolve() and not args.allow_test_split:
        print(
            "Refusing to mine DPO training pairs from held-out data/test.jsonl to prevent test leakage. "
            "Pass --source-split data/valid.jsonl (recommended) or --allow-test-split for diagnostics."
        )
        return
    if not split_path.exists():
        print(f"Split file not found: {split_path}")
        return

    report = json.loads(args.report.read_text(encoding="utf-8"))
    source_rows = [
        json.loads(line)
        for line in split_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    try:
        pairs = mine_dpo_pairs(report, source_rows)
    except ValueError as exc:
        print(str(exc))
        return

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"Mined {len(pairs)} DPO preference pairs -> {OUT_PATH}")


if __name__ == "__main__":
    main()
