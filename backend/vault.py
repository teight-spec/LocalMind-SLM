"""Obsidian-compatible Markdown vault storage with YAML frontmatter."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)


def slugify_filename(title: str) -> str:
    clean = re.sub(r"[\\/:*?\"<>|]+", "", title).strip()
    clean = re.sub(r"\s+", "_", clean)
    return clean[:50] or f"note_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


class MarkdownVault:
    def __init__(self, vault_dir: Path) -> None:
        self.vault_dir = vault_dir
        self.vault_dir.mkdir(parents=True, exist_ok=True)

    def _parse_file(self, path: Path) -> dict[str, Any]:
        raw = path.read_text(encoding="utf-8")
        meta: dict[str, Any] = {}
        body = raw
        m = FRONTMATTER_RE.match(raw)
        if m:
            try:
                loaded = yaml.safe_load(m.group(1))
                if isinstance(loaded, dict):
                    meta = loaded
            except Exception:
                meta = {}
            body = raw[m.end() :].strip()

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
        for path in sorted(
            self.vault_dir.glob("*.md"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ):
            notes.append(self._parse_file(path))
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

    def update_card(self, filename: str, card: dict[str, Any]) -> dict[str, Any] | None:
        note = self.get_note(filename)
        if not note:
            return None
        return self.save_note(
            title=card.get("title") or note["title"],
            content=note["content"],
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
