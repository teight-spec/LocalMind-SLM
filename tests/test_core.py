from __future__ import annotations

import asyncio
import json
import re
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from backend.evaluator import evaluate_faithfulness
from backend.retriever import LocalHybridRetriever, tokenize_hybrid

ROOT = Path(__file__).resolve().parent.parent


def _run_asgi(
    app: Any,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    json_body: Any | None = None,
    raw_body: bytes | None = None,
    content_type: str | None = None,
) -> tuple[int, dict[str, str], bytes]:
    parsed = urlsplit(path)
    req_headers: list[tuple[bytes, bytes]] = [
        (b"host", b"127.0.0.1:8765"),
    ]
    body_bytes = b""
    if json_body is not None:
        body_bytes = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
        req_headers.append((b"content-type", b"application/json"))
    elif raw_body is not None:
        body_bytes = raw_body
        if content_type:
            req_headers.append((b"content-type", content_type.encode("latin-1")))

    if body_bytes:
        req_headers.append((b"content-length", str(len(body_bytes)).encode("latin-1")))
    for k, v in (headers or {}).items():
        req_headers.append((k.lower().encode("latin-1"), v.encode("latin-1")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": parsed.path,
        "raw_path": parsed.path.encode("utf-8"),
        "query_string": parsed.query.encode("utf-8"),
        "headers": req_headers,
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8765),
    }

    sent = False
    status_code = 500
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def _invoke() -> None:
        nonlocal sent, status_code
        done_event = asyncio.Event()

        async def receive() -> dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await done_event.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                for hk, hv in message.get("headers", []):
                    resp_headers[hk.decode("latin-1").lower()] = hv.decode("latin-1")
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))
                if not message.get("more_body", False):
                    done_event.set()

        await app(scope, receive, send)

    asyncio.run(_invoke())
    return status_code, resp_headers, b"".join(chunks)


class RetrieverTests(unittest.TestCase):
    def test_cjk_bigrams_do_not_cross_punctuation(self):
        toks = tokenize_hybrid("人工智能，深度学习。Python3")
        self.assertIn("人工", toks)
        self.assertIn("深度", toks)
        self.assertIn("python3", toks)
        self.assertNotIn("能深", toks)

    def test_exclude_filename_and_matched_terms_explanation(self):
        retriever = LocalHybridRetriever()
        notes = [
            {
                "filename": "self.md",
                "title": "端侧小模型",
                "domain": "AI与工程",
                "tags": ["端侧", "SLM"],
                "content": "端侧小模型 端侧小模型 端侧小模型 端侧小模型 离线推理",
                "card": None,
            },
            {
                "filename": "peer.md",
                "title": "端侧推理优化",
                "domain": "AI与工程",
                "tags": ["端侧"],
                "content": "端侧小模型在本地运行的离线推理延迟分析",
                "card": None,
            },
        ]
        retriever.index(notes)
        hits = retriever.search(
            "端侧小模型 离线推理",
            top_k=3,
            exclude_filename="self.md",
        )
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["filename"], "peer.md")
        self.assertGreaterEqual(hits[0]["score"], 0.55)
        self.assertTrue(len(hits[0]["matched_terms"]) >= 1)
        self.assertTrue(all(len(t) >= 2 for t in hits[0]["matched_terms"]))

    def test_thread_safe_concurrent_index_and_search(self):
        retriever = LocalHybridRetriever()
        notes = [
            {
                "filename": f"n{i}.md",
                "title": f"笔记 {i}",
                "domain": "AI与工程",
                "tags": ["测试"],
                "content": f"第 {i} 篇本地知识库测试内容，包含检索和推理。",
                "card": None,
            }
            for i in range(10)
        ]
        retriever.index(notes)
        errors: list[Exception] = []

        def writer():
            try:
                for _ in range(30):
                    retriever.index(notes)
            except Exception as exc:
                errors.append(exc)

        def reader():
            try:
                for _ in range(30):
                    retriever.search("本地知识库 检索", top_k=3)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
        self.assertEqual(errors, [])


class EvaluatorTests(unittest.TestCase):
    def test_verbatim_vs_hallucinated_quote_grounding(self):
        source = (
            "城市的记忆像海绵一样吸水而膨胀。真正的知识不是孤立的碎片，"
            "而是不同脉络之间彼此交织的结构网络。"
        )
        faithful_card = {
            "summary": "知识并非孤立碎片，而是彼此交织的结构网络。",
            "core_arguments": [
                "城市的记忆像海绵一样吸收经验",
                "真正的知识依赖不同脉络交织的结构网络",
            ],
            "key_quotes": ["真正的知识不是孤立的碎片，而是不同脉络之间彼此交织的结构网络。"],
        }
        res_a = evaluate_faithfulness(source, faithful_card)
        self.assertEqual(res_a["grade"], "A")
        self.assertEqual(res_a["quote_grounding_rate"], 1.0)
        self.assertTrue(res_a["quote_details"][0]["grounded"])

        hallucinated_card = {
            "summary": "量子纠缠决定了宏观金融周期的波动率。",
            "core_arguments": ["高频交易系统的微观延迟受光速限制"],
            "key_quotes": ["华尔街的每一次崩盘都源于算法对流动性的错觉。"],
        }
        res_c = evaluate_faithfulness(source, hallucinated_card)
        self.assertEqual(res_c["grade"], "C")
        self.assertFalse(res_c["quote_details"][0]["grounded"])


class FrontendConformanceTests(unittest.TestCase):
    def test_teight_design_system_no_hardcoded_hex_in_html_or_js(self):
        html_text = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
        js_text = (ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
        css_text = (ROOT / "frontend" / "styles.css").read_text(encoding="utf-8")

        hex_re = re.compile(r"#[0-9a-fA-F]{3,8}\b")
        self.assertEqual(hex_re.findall(html_text), [])
        self.assertEqual(hex_re.findall(js_text), [])

        # In styles.css, hex colors may only appear in custom property declarations (--*: #...)
        for line in css_text.splitlines():
            stripped = line.strip()
            if hex_re.search(stripped):
                self.assertTrue(
                    stripped.startswith("--"),
                    f"Hardcoded hex color found outside semantic token declaration: {stripped}",
                )


class VaultTests(unittest.TestCase):
    def setUp(self):
        try:
            import yaml  # noqa: F401
        except ImportError:
            self.skipTest("pyyaml not installed in this environment")
        self.tmp = Path(tempfile.mkdtemp(prefix="lm-vault-"))

    def tearDown(self):
        if hasattr(self, "tmp"):
            shutil.rmtree(self.tmp, ignore_errors=True)

    def test_slugify_and_in_place_update_preserve_metadata(self):
        from backend.vault import MarkdownVault, parse_markdown_frontmatter, slugify_filename

        self.assertTrue(slugify_filename("...").startswith("note_"))
        self.assertNotIn("\n", slugify_filename("bad\n\x00title"))

        vault = MarkdownVault(self.tmp)
        card = {"title": "原卡片", "domain": "AI与工程", "tags": ["LoRA"]}
        created = vault.save_note(
            title="测试笔记",
            content="初始正文",
            domain="AI与工程",
            tags=["LoRA"],
            card=card,
        )
        updated = vault.update_note(
            filename=created["filename"],
            title="测试笔记（已改）",
            content="更新后的正文",
        )
        self.assertIsNotNone(updated)
        self.assertEqual(updated["filename"], created["filename"])
        self.assertEqual(updated["domain"], "AI与工程")
        self.assertEqual(updated["tags"], ["LoRA"])
        self.assertEqual(updated["card"], card)
        self.assertEqual(len(list(self.tmp.glob("*.md"))), 1)

        card2 = {"title": "新卡片", "domain": "产品与商业", "tags": ["端侧"]}
        updated2 = vault.update_card(created["filename"], card2, content="提取前编辑的新正文")
        self.assertEqual(updated2["content"], "提取前编辑的新正文")

        meta, body = parse_markdown_frontmatter("\ufeff---\n---\n正文内容")
        self.assertEqual(meta, {})
        self.assertEqual(body, "正文内容")

    def test_gb18030_file_fallback(self):
        from backend.vault import MarkdownVault

        p = self.tmp / "gbk_note.md"
        p.write_bytes("中文GB18030笔记内容".encode("gb18030"))
        vault = MarkdownVault(self.tmp)
        notes = vault.list_notes()
        self.assertEqual(len(notes), 1)
        self.assertIn("中文GB18030笔记内容", notes[0]["content"])


class EngineAndTrainingLinearTests(unittest.TestCase):
    def setUp(self):
        try:
            import pydantic  # noqa: F401
        except ImportError:
            self.skipTest("pydantic not installed in this environment")

    def _valid_card_payload(self) -> dict[str, Any]:
        return {
            "title": "看不见的城市与记忆结构",
            "domain": "文学与艺术",
            "summary": "卡尔维诺用城市隐喻人类记忆的网格与符号关系，提醒读者建立跨文本连接。",
            "core_arguments": [
                "城市是由欲望与记忆共同编织的符号系统",
                "孤立的记录只有进入关系网络后才会产生新的意义",
            ],
            "key_quotes": ["城市就像一块海绵，吸汲着这些不断涌流的记忆的潮水。"],
            "tags": ["卡尔维诺", "隐喻结构"],
            "action_items": ["为散落的读书摘录建立主题双向链接"],
        }

    def test_three_stage_parse_and_repair(self):
        from backend.slm_engine import LocalSLMEngine

        engine = LocalSLMEngine()
        valid = self._valid_card_payload()
        raw_strict = json.dumps(valid, ensure_ascii=False)

        # Stage 1: strict raw JSON
        card1, strict1, rep1 = engine._parse_and_repair(raw_strict, "备用文本")
        self.assertTrue(strict1)
        self.assertFalse(rep1)
        self.assertEqual(card1["domain"], "文学与艺术")

        # Stage 2: markdown code fence or array wrapper around valid card -> NOT marked repaired
        fenced = f"```json\n{raw_strict}\n```"
        card2, strict2, rep2 = engine._parse_and_repair(fenced, "备用文本")
        self.assertFalse(strict2)
        self.assertFalse(rep2)
        self.assertEqual(card2["title"], valid["title"])

        wrapped_array = json.dumps([valid], ensure_ascii=False)
        card2b, strict2b, rep2b = engine._parse_and_repair(wrapped_array, "备用文本")
        self.assertFalse(strict2b)
        self.assertFalse(rep2b)
        self.assertEqual(card2b["domain"], "文学与艺术")

        # Stage 3: broken output -> clean sentence fallback, preserves fallback_domain, no error boilerplate
        note_text = "卡尔维诺在《看不见的城市》中描绘了五十五座虚构城邦。每座城市都是记忆与欲望的投影。"
        card3, strict3, rep3 = engine._parse_and_repair(
            "{broken json",
            note_text,
            fallback_domain="文学与艺术",
        )
        self.assertFalse(strict3)
        self.assertTrue(rep3)
        self.assertEqual(card3["domain"], "文学与艺术")
        self.assertNotIn("输出未完全匹配列表结构", "".join(card3["core_arguments"]))
        self.assertNotIn("复核并补充本篇笔记的后续行动计划", "".join(card3["action_items"]))

    def test_eval_score_prediction_and_dpo_cross_split_guard(self):
        from training.dpo_prep import mine_dpo_pairs
        from training.eval_benchmark import score_prediction

        gold = self._valid_card_payload()
        s_ok = score_prediction(json.dumps(gold, ensure_ascii=False), gold)
        self.assertTrue(s_ok["raw_json_valid"])
        self.assertTrue(s_ok["schema_valid"])
        self.assertTrue(s_ok["domain_match"])
        self.assertEqual(s_ok["field_completeness"], 1.0)

        s_fenced = score_prediction(f"```json\n{json.dumps(gold, ensure_ascii=False)}\n```", gold)
        self.assertFalse(s_fenced["raw_json_valid"])
        self.assertFalse(s_fenced["schema_valid"])
        self.assertTrue(s_fenced["domain_match"])

        # DPO mining must reject mismatched splits rather than pairing index 0 blindly
        source_rows = [
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "请整理以下阅读笔记：\n\n城市就像一块海绵。"},
                    {"role": "assistant", "content": json.dumps(gold, ensure_ascii=False)},
                ]
            }
        ]
        mismatched_report = {
            "base_cases": [{"id": 1, "gold_title": "完全不同的另一篇测试集笔记", "schema_valid": False, "raw_output": "{}"}],
            "finetuned_cases": [],
        }
        with self.assertRaises(ValueError):
            mine_dpo_pairs(mismatched_report, source_rows)

        # Matching title with truncated raw_preview only (no raw_output) must NOT produce polluted pairs
        truncated_report = {
            "base_cases": [
                {
                    "id": 1,
                    "gold_title": gold["title"],
                    "schema_valid": False,
                    "raw_preview": "```json\n{\"title\": \"截断...",
                }
            ],
            "finetuned_cases": [],
        }
        self.assertEqual(mine_dpo_pairs(truncated_report, source_rows), [])

        # Matching title with full raw_output produces clean pair
        valid_report = {
            "base_cases": [
                {
                    "id": 1,
                    "gold_title": gold["title"],
                    "schema_valid": False,
                    "raw_output": f"```json\n{json.dumps(gold, ensure_ascii=False)}\n```",
                }
            ],
            "finetuned_cases": [],
        }
        pairs = mine_dpo_pairs(valid_report, source_rows)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["source"], "base_schema_failure")


class FastAPIRoutesLinearTests(unittest.TestCase):
    def setUp(self):
        try:
            import fastapi  # noqa: F401
            import yaml  # noqa: F401
        except ImportError:
            self.skipTest("fastapi or pyyaml not installed in this environment")

        import backend.app as app_mod
        from backend.retriever import LocalHybridRetriever
        from backend.vault import MarkdownVault

        self.app_mod = app_mod
        self.tmp = Path(tempfile.mkdtemp(prefix="lm-api-"))
        self.orig_vault = app_mod.vault
        self.orig_retriever = app_mod.retriever
        self.orig_engine = app_mod.engine

        app_mod.vault = MarkdownVault(self.tmp)
        app_mod.retriever = LocalHybridRetriever()
        app_mod.refresh_index()

    def tearDown(self):
        if hasattr(self, "app_mod"):
            self.app_mod.vault = self.orig_vault
            self.app_mod.retriever = self.orig_retriever
            self.app_mod.engine = self.orig_engine
            self.app_mod.refresh_index()
        if hasattr(self, "tmp"):
            shutil.rmtree(self.tmp, ignore_errors=True)

    def test_csrf_guard_and_status_probe(self):
        status, _, body = _run_asgi(self.app_mod.app, "GET", "/api/status")
        self.assertEqual(status, 200)
        payload = json.loads(body.decode("utf-8"))
        self.assertIn("mlx_available", payload)
        self.assertIn("model_cached", payload)
        self.assertIn("vault_path", payload)

        # Cross-site mutation blocked
        cs_status, _, _ = _run_asgi(
            self.app_mod.app,
            "POST",
            "/api/notes",
            headers={"sec-fetch-site": "cross-site"},
            json_body={"title": "x", "content": "恶意跨站写入内容测试"},
        )
        self.assertEqual(cs_status, 403)

        # External Origin blocked
        ext_status, _, _ = _run_asgi(
            self.app_mod.app,
            "POST",
            "/api/notes",
            headers={"origin": "https://evil.example.com"},
            json_body={"title": "x", "content": "外部来源写入测试"},
        )
        self.assertEqual(ext_status, 403)

    def test_repaired_card_does_not_pollute_markdown_until_confirmed(self):
        from backend.slm_engine import EngineUnavailableError

        created = self.app_mod.vault.save_note(
            title="文学读书随笔",
            content="卡尔维诺描绘了城市与记忆的结构，每座城市都折射出内心的秩序。",
            domain="文学与艺术",
            tags=["卡尔维诺"],
        )
        self.app_mod.refresh_index()

        class FakeRepairedEngine:
            base_model = "fake-slm"
            loaded_mode = "base"

            def mlx_available(self) -> bool:
                return True

            def model_cached(self) -> bool:
                return True

            def adapter_ready(self) -> bool:
                return False

            def extract_card(self, note_text: str, mode: str = "finetuned", fallback_domain: str | None = None):
                return {
                    "mode": "base",
                    "requested_mode": mode,
                    "model_id": "fake-slm",
                    "strict_json_valid": False,
                    "repaired": True,
                    "latency_sec": 0.12,
                    "tokens_per_sec": 95.0,
                    "raw_output": "{incomplete",
                    "card": {
                        "title": "文学读书随笔",
                        "domain": fallback_domain or "未分类",
                        "summary": "卡尔维诺描绘了城市与记忆的结构。",
                        "core_arguments": ["城市折射出内心的秩序"],
                        "key_quotes": ["卡尔维诺描绘了城市与记忆的结构"],
                        "tags": ["卡尔维诺", "读书笔记"],
                        "action_items": ["整理城市隐喻脉络"],
                    },
                    "faithfulness": {
                        "quote_grounding_rate": 1.0,
                        "claim_groundedness": 0.9,
                        "overall_faithfulness": 0.96,
                        "grade": "A",
                        "quote_details": [{"quote": "卡尔维诺描绘了城市与记忆的结构", "score": 1.0, "grounded": True}],
                    },
                }

        self.app_mod.engine = FakeRepairedEngine()
        st, _, raw = _run_asgi(
            self.app_mod.app,
            "POST",
            "/api/extract",
            json_body={
                "text": created["content"],
                "mode": "finetuned",
                "save_to_filename": created["filename"],
            },
        )
        self.assertEqual(st, 200)
        res = json.loads(raw.decode("utf-8"))
        self.assertFalse(res["saved_to_vault"])
        # File on disk must NOT have been polluted with unconfirmed repaired card
        self.assertIsNone(self.app_mod.vault.get_note(created["filename"])["card"])

        # Explicit user confirmation writes card cleanly
        st_put, _, _ = _run_asgi(
            self.app_mod.app,
            "PUT",
            f"/api/notes/{created['filename']}/card",
            json_body={"card": res["card"], "content": created["content"]},
        )
        self.assertEqual(st_put, 200)
        self.assertIsNotNone(self.app_mod.vault.get_note(created["filename"])["card"])

        # Unavailable engine returns 503 with clear explanation instead of 500 crash
        class FakeUnavailableEngine(FakeRepairedEngine):
            def extract_card(self, *args, **kwargs):
                raise EngineUnavailableError("未安装 Apple MLX")

        self.app_mod.engine = FakeUnavailableEngine()
        st_503, _, body_503 = _run_asgi(
            self.app_mod.app,
            "POST",
            "/api/extract",
            json_body={"text": created["content"], "mode": "finetuned"},
        )
        self.assertEqual(st_503, 503)
        self.assertIn("Apple MLX", json.loads(body_503.decode("utf-8"))["detail"])

    def test_sse_chat_stream_empty_vault_reports_offline_retrieval_mode(self):
        st, headers, raw = _run_asgi(
            self.app_mod.app,
            "POST",
            "/api/chat/stream",
            json_body={"question": "完全不存在的主题词提问", "top_k": 3},
        )
        self.assertEqual(st, 200)
        self.assertIn("text/event-stream", headers.get("content-type", ""))
        stream_text = raw.decode("utf-8")
        self.assertIn("event: citations", stream_text)
        self.assertIn("event: token", stream_text)
        self.assertIn('"mode": "offline-retrieval"', stream_text)


if __name__ == "__main__":
    unittest.main()
