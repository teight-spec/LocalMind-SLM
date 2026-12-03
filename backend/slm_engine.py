"""MLX inference engine with Base/LoRA switching, side-by-side comparison, and SSE streaming."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Iterator

from backend.evaluator import evaluate_faithfulness
from data_pipeline.schema import ALLOWED_DOMAINS, ReadingCard, SYSTEM_PROMPT

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
DEFAULT_ADAPTER_PATH = ROOT / "adapters" / "localmind_lora"


class LocalSLMEngine:
    def __init__(
        self,
        base_model: str = DEFAULT_BASE_MODEL,
        adapter_path: Path = DEFAULT_ADAPTER_PATH,
    ) -> None:
        self.base_model = base_model
        self.adapter_path = adapter_path
        self._lock = threading.Lock()
        self._loaded_mode: str | None = None
        self._model: Any = None
        self._tokenizer: Any = None

    def adapter_ready(self) -> bool:
        return (self.adapter_path / "adapters.safetensors").exists()

    def _ensure_loaded(self, mode: str) -> tuple[Any, Any]:
        target = "finetuned" if (mode == "finetuned" and self.adapter_ready()) else "base"
        if self._loaded_mode == target and self._model is not None:
            return self._model, self._tokenizer

        from mlx_lm import load

        adapter = str(self.adapter_path) if target == "finetuned" else None
        model, tokenizer = load(self.base_model, adapter_path=adapter)
        self._model = model
        self._tokenizer = tokenizer
        self._loaded_mode = target
        return model, tokenizer

    def extract_card(self, note_text: str, mode: str = "finetuned") -> dict[str, Any]:
        """Extract a structured ReadingCard JSON strictly offline + faithfulness check."""
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        with self._lock:
            model, tokenizer = self._ensure_loaded(mode)
            actual_mode = self._loaded_mode or "base"

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"请整理以下阅读笔记：\n\n{note_text.strip()}"},
            ]
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            sampler = make_sampler(temp=0.05)

            t0 = time.perf_counter()
            raw_output = generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=512,
                sampler=sampler,
                verbose=False,
            )
            elapsed = time.perf_counter() - t0
            out_tokens = len(tokenizer.encode(raw_output))

        parsed, strict_valid, repaired = self._parse_and_repair(raw_output, note_text)
        faithfulness = evaluate_faithfulness(note_text, parsed)

        return {
            "mode": actual_mode,
            "model_id": self.base_model,
            "strict_json_valid": strict_valid,
            "repaired": repaired,
            "latency_sec": round(elapsed, 2),
            "tokens_per_sec": round(out_tokens / max(elapsed, 1e-6), 1),
            "raw_output": raw_output.strip(),
            "card": parsed,
            "faithfulness": faithfulness,
        }

    def compare_extract(self, note_text: str) -> dict[str, Any]:
        """Run Base vs. Fine-Tuned LoRA back-to-back on the exact same note."""
        base_res = self.extract_card(note_text, mode="base")
        ft_res = self.extract_card(note_text, mode="finetuned")
        return {"base": base_res, "finetuned": ft_res}

    def _parse_and_repair(
        self, raw_output: str, fallback_text: str
    ) -> tuple[dict[str, Any], bool, bool]:
        text = raw_output.strip()
        try:
            obj = json.loads(text)
            card = ReadingCard.model_validate(obj)
            return card.model_dump(), True, False
        except Exception:
            pass

        start = text.find("{")
        end = text.rfind("}")
        obj: dict[str, Any] = {}
        if start != -1 and end > start:
            try:
                candidate = json.loads(text[start : end + 1])
                if isinstance(candidate, dict):
                    obj = candidate
            except Exception:
                obj = {}

        domain = obj.get("domain")
        if domain not in ALLOWED_DOMAINS:
            domain = "AI与工程"

        def ensure_list(val: Any, default: list[str], max_len: int) -> list[str]:
            if isinstance(val, list):
                cleaned = [str(x).strip() for x in val if str(x).strip()]
                if cleaned:
                    return cleaned[:max_len]
            if isinstance(val, str) and val.strip():
                return [val.strip()]
            return default

        repaired_card = {
            "title": str(obj.get("title") or fallback_text[:18].strip() or "未命名知识卡片")[:40],
            "domain": domain,
            "summary": str(obj.get("summary") or fallback_text[:80].strip())[:160],
            "core_arguments": ensure_list(
                obj.get("core_arguments"),
                ["输出未完全匹配列表结构，已按容错规则提取摘要字段"],
                4,
            ),
            "key_quotes": ensure_list(
                obj.get("key_quotes"),
                [fallback_text[:50].strip()],
                3,
            ),
            "tags": ensure_list(obj.get("tags"), [domain, "阅读笔记"], 5),
            "action_items": ensure_list(
                obj.get("action_items"),
                ["复核并补充本篇笔记的后续行动计划"],
                3,
            ),
        }
        return repaired_card, False, True

    def _build_rag_messages(
        self, question: str, context_notes: list[dict[str, Any]]
    ) -> list[dict[str, str]]:
        context_blocks = []
        for idx, item in enumerate(context_notes, start=1):
            context_blocks.append(
                f"[来源{idx}: {item['filename']} | 标题: {item['title']}]\n{item['content'][:650]}"
            )
        joined_ctx = "\n\n".join(context_blocks)
        rag_system = (
            "你是 LocalMind-SLM 离线隐私知识问答助手。"
            "请严格依据以下【本地笔记片段】用简洁清晰的中文回答用户问题，"
            "并在引用观点时标注来源文件名（例如 [来源1: xxx.md]）。"
            "如果本地笔记里没有提到相关内容，请直接说明，切勿编造。"
        )
        return [
            {"role": "system", "content": rag_system},
            {"role": "user", "content": f"【本地笔记片段】\n{joined_ctx}\n\n【用户问题】\n{question}"},
        ]

    def rag_chat(
        self,
        question: str,
        context_notes: list[dict[str, Any]],
        mode: str = "base",
    ) -> dict[str, Any]:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        if not context_notes:
            return {
                "answer": "本地知识库中暂未检索到与该问题直接相关的笔记。你可以先导入或新建相关 Markdown 笔记后再提问。",
                "citations": [],
                "latency_sec": 0.0,
                "mode": "offline-retrieval",
            }

        messages = self._build_rag_messages(question, context_notes)
        with self._lock:
            model, tokenizer = self._ensure_loaded(mode)
            actual_mode = self._loaded_mode or "base"
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            sampler = make_sampler(temp=0.2)
            t0 = time.perf_counter()
            answer = generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=450,
                sampler=sampler,
                verbose=False,
            )
            elapsed = time.perf_counter() - t0

        return {
            "answer": answer.strip(),
            "citations": [
                {
                    "filename": n["filename"],
                    "title": n["title"],
                    "domain": n["domain"],
                    "score": n["score"],
                }
                for n in context_notes
            ],
            "latency_sec": round(elapsed, 2),
            "mode": actual_mode,
        }

    def stream_rag_chat(
        self,
        question: str,
        context_notes: list[dict[str, Any]],
        mode: str = "base",
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield named SSE events: ('citations', ...), ('token', ...), ('done', ...)."""
        citations = [
            {
                "filename": n["filename"],
                "title": n["title"],
                "domain": n["domain"],
                "score": n["score"],
            }
            for n in context_notes
        ]
        yield ("citations", {"citations": citations})

        if not context_notes:
            yield (
                "token",
                {"text": "本地知识库中暂未检索到与该问题直接相关的笔记。你可以先导入或新建相关 Markdown 笔记后再提问。"},
            )
            yield ("done", {"ttft_sec": 0.0, "latency_sec": 0.0, "tokens_per_sec": 0.0})
            return

        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        messages = self._build_rag_messages(question, context_notes)
        with self._lock:
            model, tokenizer = self._ensure_loaded(mode)
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            sampler = make_sampler(temp=0.2)
            t0 = time.perf_counter()
            ttft: float | None = None
            tok_count = 0

            for resp in stream_generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=450,
                sampler=sampler,
            ):
                if ttft is None:
                    ttft = time.perf_counter() - t0
                tok_count += 1
                yield ("token", {"text": resp.text})

            total = time.perf_counter() - t0
            yield (
                "done",
                {
                    "ttft_sec": round(ttft or 0.0, 2),
                    "latency_sec": round(total, 2),
                    "tokens_per_sec": round(tok_count / max(total, 1e-6), 1),
                },
            )
