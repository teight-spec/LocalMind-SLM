"""MLX inference engine with Base/LoRA switching, side-by-side comparison, and SSE streaming."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Iterator

from backend.evaluator import evaluate_faithfulness
from data_pipeline.schema import ALLOWED_DOMAINS, ReadingCard, SYSTEM_PROMPT

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
DEFAULT_ADAPTER_PATH = ROOT / "adapters" / "localmind_lora"
OFFLINE_EMPTY_ANSWER = (
    "本地知识库中暂未检索到与该问题直接相关的笔记。你可以先导入或新建相关 Markdown 笔记后再提问。"
)
CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)
SENTENCE_SPLIT_RE = re.compile(r"[。！？!?；;\n]+")


class EngineUnavailableError(RuntimeError):
    """Raised when Apple Silicon MLX runtime is unavailable in the current environment."""


def _try_parse_json_value(text: str) -> Any | None:
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def _try_validate_card(obj: Any) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    try:
        return ReadingCard.model_validate(obj).model_dump()
    except Exception:
        return None


def _unwrap_dict(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value
    if isinstance(value, list) and value and isinstance(value[0], dict):
        return value[0]
    return None


def _extract_candidate_dict(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    fence_match = CODE_FENCE_RE.match(stripped)
    body = fence_match.group(1).strip() if fence_match else stripped

    direct = _unwrap_dict(_try_parse_json_value(body))
    if direct is not None:
        return direct

    arr_start, arr_end = body.find("["), body.rfind("]")
    if arr_start != -1 and arr_end > arr_start:
        from_arr = _unwrap_dict(_try_parse_json_value(body[arr_start : arr_end + 1]))
        if from_arr is not None:
            return from_arr

    obj_start, obj_end = body.find("{"), body.rfind("}")
    if obj_start == -1 or obj_end <= obj_start:
        return None
    return _unwrap_dict(_try_parse_json_value(body[obj_start : obj_end + 1]))


def _split_clean_sentences(text: str) -> list[str]:
    cleaned = [seg.strip(" \t\r\n-*>#") for seg in SENTENCE_SPLIT_RE.split(text)]
    return [seg for seg in cleaned if len(seg) >= 4]


def _coerce_str_list(val: Any, fallback: list[str], max_len: int) -> list[str]:
    if isinstance(val, list):
        cleaned = [str(x).strip() for x in val if str(x).strip()]
        if cleaned:
            return cleaned[:max_len]
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    return fallback[:max_len]


def _format_citations(context_notes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "filename": n["filename"],
            "title": n["title"],
            "domain": n["domain"],
            "score": n["score"],
            "matched_terms": list(n.get("matched_terms") or []),
            "snippet": n.get("snippet", ""),
        }
        for n in context_notes
    ]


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

    @property
    def loaded_mode(self) -> str | None:
        return self._loaded_mode

    def adapter_ready(self) -> bool:
        return (self.adapter_path / "adapters.safetensors").exists()

    def mlx_available(self) -> bool:
        return importlib.util.find_spec("mlx_lm") is not None

    def model_cached(self) -> bool:
        local_path = Path(self.base_model).expanduser()
        if local_path.exists():
            return True
        hub_cache = os.environ.get("HF_HUB_CACHE")
        if hub_cache:
            hub_dir = Path(hub_cache).expanduser()
        else:
            hf_home = Path(
                os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")
            ).expanduser()
            hub_dir = hf_home / "hub"
        snapshots = hub_dir / f"models--{self.base_model.replace('/', '--')}" / "snapshots"
        if not snapshots.is_dir():
            return False
        return any(snapshots.iterdir())

    def _require_mlx(self) -> None:
        if not self.mlx_available():
            raise EngineUnavailableError(
                "当前环境未检测到 Apple Silicon MLX 推理引擎（mlx-lm）；本地笔记管理与混合检索仍可正常使用。"
            )

    def _ensure_loaded(self, mode: str) -> tuple[Any, Any]:
        self._require_mlx()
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

    def extract_card(
        self,
        note_text: str,
        mode: str = "finetuned",
        fallback_domain: str | None = None,
    ) -> dict[str, Any]:
        """Extract a structured ReadingCard JSON strictly offline + faithfulness check."""
        self._require_mlx()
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

        parsed, strict_valid, repaired = self._parse_and_repair(
            raw_output,
            note_text,
            fallback_domain=fallback_domain,
        )
        faithfulness = evaluate_faithfulness(note_text, parsed)

        return {
            "mode": actual_mode,
            "requested_mode": mode,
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
        self,
        raw_output: str,
        fallback_text: str,
        fallback_domain: str | None = None,
    ) -> tuple[dict[str, Any], bool, bool]:
        text = raw_output.strip()

        # Stage 1: Strict raw JSON object compliant with ReadingCard schema.
        strict_obj = _try_parse_json_value(text)
        strict_card = _try_validate_card(strict_obj)
        if strict_card is not None:
            return strict_card, True, False

        # Stage 2: Unwrapped valid JSON (e.g. ```json fence or single-item array) with full schema compliance.
        candidate = _extract_candidate_dict(text)
        unwrapped_card = _try_validate_card(candidate)
        if unwrapped_card is not None:
            return unwrapped_card, False, False

        # Stage 3: Clean sentence-grounded fallback without injecting system error boilerplate.
        obj = candidate or {}
        raw_domain = obj.get("domain")
        if raw_domain in ALLOWED_DOMAINS:
            domain = str(raw_domain)
        elif fallback_domain in ALLOWED_DOMAINS:
            domain = str(fallback_domain)
        else:
            domain = "未分类"

        sentences = _split_clean_sentences(fallback_text)
        first_sentence = sentences[0] if sentences else fallback_text.strip()[:80]
        default_args = [s[:90] for s in sentences[:3]] or [first_sentence or "待补充核心论点"]
        default_quotes = [first_sentence[:80]] if first_sentence else ["待从原文挑选关键句"]
        title = str(obj.get("title") or first_sentence[:18] or "未命名读书卡片").strip()[:40]
        default_tags = [domain, "读书笔记"] if domain != "未分类" else ["读书笔记", "待归类"]

        repaired_card = {
            "title": title,
            "domain": domain,
            "summary": str(obj.get("summary") or first_sentence or fallback_text[:80].strip())[:160],
            "core_arguments": _coerce_str_list(obj.get("core_arguments"), default_args, 4),
            "key_quotes": _coerce_str_list(obj.get("key_quotes"), default_quotes, 3),
            "tags": _coerce_str_list(obj.get("tags"), default_tags, 5),
            "action_items": _coerce_str_list(
                obj.get("action_items"),
                [f"结合《{title}》梳理一条可实践的延伸思考"],
                3,
            ),
        }
        return repaired_card, False, True

    def _build_rag_messages(
        self, question: str, context_notes: list[dict[str, Any]]
    ) -> list[dict[str, str]]:
        context_blocks = [
            f"[来源{idx}: {item['filename']} | 标题: {item['title']}]\n{item['content'][:650]}"
            for idx, item in enumerate(context_notes, start=1)
        ]
        joined_ctx = "\n\n".join(context_blocks)
        rag_system = (
            "你是 LocalMind-SLM 离线隐私知识问答助手。"
            "请严格依据以下【本地笔记片段】用简洁清晰的中文回答用户问题，"
            "并在引用观点时标注来源标题或文件名（例如 [来源1: xxx.md]）。"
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
        if not context_notes:
            return {
                "answer": OFFLINE_EMPTY_ANSWER,
                "citations": [],
                "latency_sec": 0.0,
                "mode": "offline-retrieval",
            }

        self._require_mlx()
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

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
            "citations": _format_citations(context_notes),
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
        if not context_notes:
            yield ("citations", {"citations": []})
            yield ("token", {"text": OFFLINE_EMPTY_ANSWER})
            yield (
                "done",
                {
                    "ttft_sec": 0.0,
                    "latency_sec": 0.0,
                    "tokens_per_sec": 0.0,
                    "mode": "offline-retrieval",
                },
            )
            return

        self._require_mlx()
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        messages = self._build_rag_messages(question, context_notes)
        citations = _format_citations(context_notes)

        self._lock.acquire()
        try:
            model, tokenizer = self._ensure_loaded(mode)
            actual_mode = self._loaded_mode or "base"
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            sampler = make_sampler(temp=0.2)
            yield ("citations", {"citations": citations})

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
                    "mode": actual_mode,
                },
            )
        finally:
            self._lock.release()
