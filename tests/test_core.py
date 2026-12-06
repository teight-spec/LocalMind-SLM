from __future__ import annotations

import shutil
import tempfile
import threading
import unittest
from pathlib import Path

from backend.retriever import LocalHybridRetriever, tokenize_hybrid


class RetrieverTests(unittest.TestCase):
    def test_cjk_bigrams_do_not_cross_punctuation(self):
        toks = tokenize_hybrid("人工智能，深度学习。Python3")
        self.assertIn("人工", toks)
        self.assertIn("深度", toks)
        self.assertIn("python3", toks)
        # Must NOT merge across Chinese comma
        self.assertNotIn("能深", toks)

    def test_exclude_filename_before_bm25_normalization(self):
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
                "content": "端侧小模型在本地运行的推理延迟分析",
                "card": None,
            },
        ]
        retriever.index(notes)
        hits = retriever.search(
            "端侧小模型 端侧小模型 端侧小模型 离线推理",
            top_k=3,
            exclude_filename="self.md",
        )
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["filename"], "peer.md")
        # Because self.md is excluded before max_bm25, peer.md gets full BM25 norm (0.55+)
        self.assertGreaterEqual(hits[0]["score"], 0.55)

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

        # update_card persists edited text
        card2 = {"title": "新卡片", "domain": "产品与商业", "tags": ["端侧"]}
        updated2 = vault.update_card(created["filename"], card2, content="提取前编辑的新正文")
        self.assertEqual(updated2["content"], "提取前编辑的新正文")

        # BOM & empty frontmatter parsing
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


if __name__ == "__main__":
    unittest.main()
