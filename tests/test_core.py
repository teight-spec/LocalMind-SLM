"""Unit and API tests for schema validation, groundedness checks, vault, and retrieval."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import app
from backend.evaluator import evaluate_faithfulness
from backend.retriever import LocalHybridRetriever
from backend.vault import MarkdownVault
from data_pipeline.schema import ReadingCard


class TestLocalMindCore(unittest.TestCase):
    def test_reading_card_schema_strictness(self) -> None:
        valid = ReadingCard.model_validate(
            {
                "title": "测试卡片标题",
                "domain": "AI与工程",
                "summary": "这是一条满足最小长度要求的中文核心摘要测试文本。",
                "core_arguments": ["论点一", "论点二"],
                "key_quotes": ["原文金句"],
                "tags": ["端侧AI", "评测"],
                "action_items": ["补充单元测试"],
            }
        )
        self.assertEqual(valid.domain, "AI与工程")

        with self.assertRaises(Exception):
            ReadingCard.model_validate({"title": "缺少必填字段", "domain": "非法领域"})

    def test_faithfulness_evaluator_detects_grounding_vs_hallucination(self) -> None:
        source = "黄仁宇在《万历十五年》指出，缺乏数目字管理会让庞大帝国陷入空转和僵化。"
        good_card = {
            "summary": "黄仁宇指出缺乏数目字管理会导致帝国体系僵化空转。",
            "core_arguments": ["庞大组织缺乏数目字管理容易陷入空转"],
            "key_quotes": ["缺乏数目字管理会让庞大帝国陷入空转和僵化"],
        }
        bad_card = {
            "summary": "牛顿在伦敦皇家学会发表了全新的量子力学引力方程。",
            "core_arguments": ["火星基地完成了首次聚变发电实验"],
            "key_quotes": ["这是一句原文里根本不存在的捏造金句"],
        }
        good_res = evaluate_faithfulness(source, good_card)
        bad_res = evaluate_faithfulness(source, bad_card)

        self.assertEqual(good_res["grade"], "A")
        self.assertEqual(good_res["quote_grounding_rate"], 1.0)
        self.assertEqual(bad_res["grade"], "C")
        self.assertEqual(bad_res["quote_grounding_rate"], 0.0)

    def test_markdown_vault_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            v = MarkdownVault(Path(tmp))
            created = v.save_note(
                title="Obsidian 兼容测试",
                content="纯文本 Markdown 保证数据主权。",
                domain="产品与商业",
                tags=["LocalFirst", "Markdown"],
            )
            loaded = v.get_note(created["filename"])
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded["title"], "Obsidian 兼容测试")
            self.assertIn("LocalFirst", loaded["tags"])
            self.assertTrue(v.delete_note(created["filename"]))

    def test_hybrid_retriever_ranks_relevant_note_first(self) -> None:
        r = LocalHybridRetriever()
        r.index(
            [
                {
                    "filename": "a.md",
                    "title": "卡尔维诺《看不见的城市》",
                    "domain": "文学与艺术",
                    "tags": ["卡尔维诺", "威尼斯"],
                    "content": "五十五座城池都是威尼斯的倒影。",
                },
                {
                    "filename": "b.md",
                    "title": "Apple MLX 统一内存与 LoRA 微调",
                    "domain": "AI与工程",
                    "tags": ["MLX", "LoRA"],
                    "content": "在 Apple M4 上做 4-bit 量化微调。",
                },
            ]
        )
        hits = r.search("Apple M4 LoRA 微调", top_k=2)
        self.assertEqual(hits[0]["filename"], "b.md")

    def test_fastapi_endpoints(self) -> None:
        client = TestClient(app)
        self.assertEqual(client.get("/").status_code, 200)

        st = client.get("/api/status").json()
        self.assertEqual(st["version"], "2.0.0")

        notes = client.get("/api/notes").json()["notes"]
        self.assertGreaterEqual(len(notes), 6)

        graph = client.get("/api/graph").json()
        self.assertEqual(len(graph["nodes"]), len(notes))
        self.assertGreater(len(graph["edges"]), 0)

        ev = client.get("/api/eval").json()
        self.assertIsNotNone(ev["dataset_stats"])
        self.assertIsNotNone(ev["report"])


if __name__ == "__main__":
    unittest.main()
