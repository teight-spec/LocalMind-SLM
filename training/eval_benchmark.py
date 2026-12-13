"""Evaluate base model vs. LoRA adapter on data/test.jsonl without output post-processing."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data_pipeline.schema import ReadingCard

BASE_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
ADAPTER_PATH = str(ROOT / "adapters" / "localmind_lora")
TEST_PATH = ROOT / "data" / "test.jsonl"
REPORT_PATH = ROOT / "eval_results" / "benchmark_report.json"

REQUIRED_FIELDS = (
    "title",
    "domain",
    "summary",
    "core_arguments",
    "key_quotes",
    "tags",
    "action_items",
)


def extract_json_lenient(text: str) -> dict[str, Any] | None:
    """Fallback parser used ONLY to inspect domain accuracy even when raw JSON fails."""
    stripped = text.strip()
    arr_start, arr_end = stripped.find("["), stripped.rfind("]")
    if arr_start != -1 and arr_end > arr_start:
        try:
            loaded_arr = json.loads(stripped[arr_start : arr_end + 1])
            if isinstance(loaded_arr, list) and loaded_arr and isinstance(loaded_arr[0], dict):
                return loaded_arr[0]
        except ValueError:
            pass

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        loaded = json.loads(stripped[start : end + 1])
    except ValueError:
        return None
    return loaded if isinstance(loaded, dict) else None


def _parse_strict_dict(text: str) -> dict[str, Any] | None:
    try:
        obj = json.loads(text)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def _is_valid_reading_card(obj: dict[str, Any] | None) -> bool:
    if obj is None:
        return False
    try:
        ReadingCard.model_validate(obj)
        return True
    except Exception:
        return False


def _has_non_empty_field(val: Any) -> bool:
    if isinstance(val, str):
        return bool(val.strip())
    if isinstance(val, list):
        return len(val) > 0
    return False


def score_prediction(raw_output: str, gold: dict[str, Any]) -> dict[str, Any]:
    text = raw_output.strip()
    strict_obj = _parse_strict_dict(text)
    schema_valid = _is_valid_reading_card(strict_obj)
    diag_obj = strict_obj if strict_obj is not None else extract_json_lenient(text)

    if not isinstance(diag_obj, dict):
        return {
            "raw_json_valid": False,
            "schema_valid": False,
            "domain_match": False,
            "field_completeness": 0.0,
        }

    present = sum(1 for key in REQUIRED_FIELDS if _has_non_empty_field(diag_obj.get(key)))
    return {
        "raw_json_valid": strict_obj is not None,
        "schema_valid": schema_valid,
        "domain_match": diag_obj.get("domain") == gold.get("domain"),
        "field_completeness": round(present / len(REQUIRED_FIELDS), 4),
    }


def evaluate_model(
    label: str,
    model_id: str,
    adapter_path: str | None,
    test_rows: list[dict],
) -> dict[str, Any]:
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    print(f"\n=== Evaluating [{label}] ===")
    model, tokenizer = load(model_id, adapter_path=adapter_path)
    sampler = make_sampler(temp=0.0)

    cases: list[dict[str, Any]] = []
    total_latency = 0.0
    total_tokens = 0

    for idx, row in enumerate(test_rows):
        msgs = row["messages"]
        gold = json.loads(msgs[2]["content"])
        prompt = tokenizer.apply_chat_template(
            msgs[:2], tokenize=False, add_generation_prompt=True
        )

        t0 = time.perf_counter()
        output = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=512,
            sampler=sampler,
            verbose=False,
        )
        dt = time.perf_counter() - t0
        out_tokens = len(tokenizer.encode(output))
        total_latency += dt
        total_tokens += out_tokens

        metrics = score_prediction(output, gold)
        cases.append(
            {
                "id": idx + 1,
                "gold_title": gold["title"],
                "gold_domain": gold["domain"],
                "latency_sec": round(dt, 2),
                "output_tokens": out_tokens,
                **metrics,
                "raw_output": output.strip(),
                "raw_preview": output.strip()[:260],
            }
        )
        print(
            f"  [{idx+1:02d}/{len(test_rows)}] "
            f"raw_json={metrics['raw_json_valid']} "
            f"schema={metrics['schema_valid']} "
            f"domain={metrics['domain_match']} "
            f"lat={dt:.2f}s"
        )

    n = len(cases)
    rel_adapter = (
        str(Path(adapter_path).resolve().relative_to(ROOT))
        if adapter_path and Path(adapter_path).resolve().is_relative_to(ROOT)
        else adapter_path
    )
    summary = {
        "label": label,
        "model_id": model_id,
        "adapter_path": rel_adapter,
        "num_test_samples": n,
        "raw_json_valid_rate": round(sum(c["raw_json_valid"] for c in cases) / n, 4),
        "schema_compliance_rate": round(sum(c["schema_valid"] for c in cases) / n, 4),
        "domain_accuracy": round(sum(c["domain_match"] for c in cases) / n, 4),
        "avg_field_completeness": round(
            sum(c["field_completeness"] for c in cases) / n, 4
        ),
        "avg_latency_sec": round(total_latency / n, 2),
        "avg_tokens_per_sec": round(total_tokens / max(total_latency, 1e-6), 1),
    }
    return {"summary": summary, "cases": cases}


def main() -> None:
    test_rows = [
        json.loads(line)
        for line in TEST_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    base_res = evaluate_model("Base SLM (Untuned)", BASE_MODEL, None, test_rows)
    ft_res = evaluate_model(
        "LocalMind-SLM (LoRA Fine-Tuned)", BASE_MODEL, ADAPTER_PATH, test_rows
    )

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware": "Apple M4 (16 GB Unified Memory, Metal GPU)",
        "base_model": BASE_MODEL,
        "adapter_path": "adapters/localmind_lora",
        "test_set_size": len(test_rows),
        "base": base_res["summary"],
        "finetuned": ft_res["summary"],
        "delta": {
            "raw_json_valid_rate": round(
                ft_res["summary"]["raw_json_valid_rate"]
                - base_res["summary"]["raw_json_valid_rate"],
                4,
            ),
            "schema_compliance_rate": round(
                ft_res["summary"]["schema_compliance_rate"]
                - base_res["summary"]["schema_compliance_rate"],
                4,
            ),
            "domain_accuracy": round(
                ft_res["summary"]["domain_accuracy"]
                - base_res["summary"]["domain_accuracy"],
                4,
            ),
            "avg_field_completeness": round(
                ft_res["summary"]["avg_field_completeness"]
                - base_res["summary"]["avg_field_completeness"],
                4,
            ),
        },
        "base_cases": base_res["cases"],
        "finetuned_cases": ft_res["cases"],
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== Benchmark Summary ===")
    print(json.dumps({"base": report["base"], "finetuned": report["finetuned"], "delta": report["delta"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
