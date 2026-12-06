"""Obsidian-compatible Markdown vault storage with YAML frontmatter."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*(?:\n|$)", re.DOTALL)
EMPTY_FRONTMATTER_RE = re.compile(r"^---\s*\n---\s*(?:\n|$)")


def slugify_filename(title: str) -> str:
    clean = re.sub(r"[\x00-\x1f\x7f\\/:*?\"<>|]+", "", title).strip()
    clean = re.sub(r"\s+", "_", clean)
    clean = clean.strip("._ ")
    if not clean or clean in (".", ".."):
        return f"note_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    return clean[:50]


def parse_markdown_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    text = raw.lstrip("\ufeff")
    meta: dict[str, Any] = {}
    body = text
    m = FRONTMATTER_RE.match(text)
    if m:
        try:
            loaded = yaml.safe_load(m.group(1))
            if isinstance(loaded, dict):
                meta = loaded
        except Exception:
            meta = {}
        body = text[m.end() :].strip()
    else:
        m_empty = EMPTY_FRONTMATTER_RE.match(text)
        if m_empty:
            body = text[m_empty.end() :].strip()
    return meta, body


def _read_text_fallback(path: Path) -> str:
    raw_bytes = path.read_bytes()
    try:
        return raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw_bytes.decode("gb18030", errors="replace")


class MarkdownVault:
    def __init__(self, vault_dir: Path) -> None:
        self.vault_dir = vault_dir
        self.vault_dir.mkdir(parents=True, exist_ok=True)

    def _parse_file(self, path: Path) -> dict[str, Any]:
        raw = _read_text_fallback(path)
        meta, body = parse_markdown_frontmatter(raw)

        stat = path.stat()
        card = meta.get("card") if isinstance(meta.get("card"), dict) else None
        title = meta.get("title") or (card.get("title") if card else None) or path.stem
        domain = meta.get("domain") or (card.get("domain") if card else "未分类")
        tags = meta.get("tags") or (card.get("tags") if card else [])
        if not isinstance(tags, list):
            tags = [str(tags)]

        return {
            "id": path.name,
            "filename": path.name,
            "title": str(title),
            "domain": str(domain),
            "tags": [str(t) for t in tags],
            "updated_at": meta.get(
                "updated_at",
                datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
            ),
            "content": body,
            "card": card,
        }

    def list_notes(self) -> list[dict[str, Any]]:
        notes = []
        candidates = []
        for path in self.vault_dir.glob("*.md"):
            try:
                candidates.append((path.stat().st_mtime, path))
            except OSError:
                continue
        for _, path in sorted(candidates, key=lambda item: item[0], reverse=True):
            try:
                notes.append(self._parse_file(path))
            except OSError:
                continue
        return notes

    def get_note(self, filename: str) -> dict[str, Any] | None:
        safe_name = Path(filename).name
        path = self.vault_dir / safe_name
        if not path.exists() or path.suffix != ".md":
            return None
        return self._parse_file(path)

    def save_note(
        self,
        title: str,
        content: str,
        domain: str = "未分类",
        tags: list[str] | None = None,
        card: dict[str, Any] | None = None,
        filename: str | None = None,
    ) -> dict[str, Any]:
        if filename:
            safe_name = Path(filename).name
            if not safe_name.endswith(".md"):
                safe_name += ".md"
        else:
            base = slugify_filename(title)
            safe_name = f"{base}.md"
            idx = 2
            while (self.vault_dir / safe_name).exists():
                safe_name = f"{base}_{idx}.md"
                idx += 1

        meta: dict[str, Any] = {
            "title": title,
            "domain": domain,
            "tags": tags or [],
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
        if card:
            meta["card"] = card

        fm = yaml.safe_dump(meta, allow_unicode=True, sort_keys=False).strip()
        full_text = f"---\n{fm}\n---\n\n{content.strip()}\n"
        path = self.vault_dir / safe_name
        path.write_text(full_text, encoding="utf-8")
        return self._parse_file(path)

    def update_note(
        self,
        filename: str,
        title: str,
        content: str,
        domain: str | None = None,
        tags: list[str] | None = None,
    ) -> dict[str, Any] | None:
        note = self.get_note(filename)
        if not note:
            return None
        return self.save_note(
            title=title,
            content=content,
            domain=domain if domain is not None else note["domain"],
            tags=tags if tags is not None else note["tags"],
            card=note["card"],
            filename=note["filename"],
        )

    def update_card(
        self,
        filename: str,
        card: dict[str, Any],
        content: str | None = None,
    ) -> dict[str, Any] | None:
        note = self.get_note(filename)
        if not note:
            return None
        return self.save_note(
            title=card.get("title") or note["title"],
            content=content if content is not None else note["content"],
            domain=card.get("domain") or note["domain"],
            tags=card.get("tags") or note["tags"],
            card=card,
            filename=note["filename"],
        )

    def delete_note(self, filename: str) -> bool:
        safe_name = Path(filename).name
        path = self.vault_dir / safe_name
        if path.exists() and path.suffix == ".md":
            path.unlink()
            return True
        return False
