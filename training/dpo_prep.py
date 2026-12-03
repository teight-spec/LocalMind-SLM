"""Build DPO preference pairs (prompt, chosen, rejected) from benchmark failures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.evaluator import evaluate_faithfulness

REPORT_PATH = ROOT / "eval_results" / "benchmark_report.json"
TEST_PATH = ROOT / "data" / "test.jsonl"
OUT_PATH = ROOT / "data" / "dpo_pairs.jsonl"


def main() -> None:
    if not REPORT_PATH.exists():
        print("No eval_results/benchmark_report.json found. Run eval_benchmark.py first.")
        return

    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    test_rows = [
        json.loads(line)
        for line in TEST_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    pairs: list[dict] = []

    for idx, row in enumerate(test_rows):
        prompt = row["messages"][1]["content"]
        gold_str = row["messages"][2]["content"]

        # 1. Mine Base format/schema failures
        if idx < len(report.get("base_cases", [])):
            bc = report["base_cases"][idx]
            if not bc.get("schema_valid"):
                pairs.append(
                    {
                        "source": "base_schema_failure",
                        "case_id": bc["id"],
                        "reason": "Raw JSON / Pydantic Schema violation (markdown fence or array wrapper)",
                        "prompt": prompt,
                        "chosen": gold_str,
                        "rejected": bc.get("raw_preview", ""),
                    }
                )

        # 2. Mine LoRA domain or faithfulness weaknesses
        if idx < len(report.get("finetuned_cases", [])):
            fc = report["finetuned_cases"][idx]
            raw_prev = fc.get("raw_preview", "")
            reason_parts = []
            if not fc.get("domain_match"):
                reason_parts.append(f"Domain mismatch (expected {fc['gold_domain']})")
            try:
                parsed = json.loads(raw_prev)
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
                        "rejected": raw_prev,
                    }
                )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"Mined {len(pairs)} DPO preference pairs -> {OUT_PATH}")


if __name__ == "__main__":
    main()
