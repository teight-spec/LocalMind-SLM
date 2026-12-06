"""Build DPO preference pairs (prompt, chosen, rejected) from benchmark failures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.evaluator import evaluate_faithfulness

REPORT_PATH = ROOT / "eval_results" / "benchmark_report.json"
VALID_PATH = ROOT / "data" / "valid.jsonl"
TEST_PATH = ROOT / "data" / "test.jsonl"
OUT_PATH = ROOT / "data" / "dpo_pairs.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine DPO preference pairs from non-test validation/benchmark failures.")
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

    pairs: list[dict] = []

    for idx, row in enumerate(source_rows):
        prompt = row["messages"][1]["content"]
        gold_str = row["messages"][2]["content"]

        # 1. Mine Base format/schema failures
        if idx < len(report.get("base_cases", [])):
            bc = report["base_cases"][idx]
            if not bc.get("schema_valid"):
                rejected = bc.get("raw_output") or bc.get("raw_preview", "")
                pairs.append(
                    {
                        "source": "base_schema_failure",
                        "case_id": bc["id"],
                        "reason": "Raw JSON / Pydantic Schema violation (markdown fence or array wrapper)",
                        "prompt": prompt,
                        "chosen": gold_str,
                        "rejected": rejected,
                    }
                )

        # 2. Mine LoRA domain or faithfulness weaknesses using full raw_output
        if idx < len(report.get("finetuned_cases", [])):
            fc = report["finetuned_cases"][idx]
            raw_full = fc.get("raw_output") or fc.get("raw_preview", "")
            reason_parts = []
            if not fc.get("domain_match"):
                reason_parts.append(f"Domain mismatch (expected {fc['gold_domain']})")
            try:
                parsed = json.loads(raw_full)
                faith = evaluate_faithfulness(prompt, parsed)
                if faith["overall_faithfulness"] < 0.8:
                    reason_parts.append(
                        f"Low faithfulness ({faith['overall_faithfulness']})"
                    )
            except Exception:
                pass

            if reason_parts:
                pairs.append(
                    {
                        "source": "lora_hard_negative",
                        "case_id": fc["id"],
                        "reason": "; ".join(reason_parts),
                        "prompt": prompt,
                        "chosen": gold_str,
                        "rejected": raw_full,
                    }
                )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"Mined {len(pairs)} DPO preference pairs -> {OUT_PATH}")


if __name__ == "__main__":
    main()
