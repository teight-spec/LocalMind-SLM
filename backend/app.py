"""FastAPI routes for vault storage, card extraction, graph, and local RAG."""

from __future__ import annotations

import json
import os
import platform
import threading
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.retriever import LocalHybridRetriever
from backend.slm_engine import (
    DEFAULT_BASE_MODEL,
    EngineUnavailableError,
    LocalSLMEngine,
)
from backend.vault import (
    MarkdownVault,
    decode_note_bytes,
    normalize_note_metadata,
    parse_markdown_frontmatter,
)

ROOT = Path(__file__).resolve().parent.parent


def _resolve_vault_dir() -> Path:
    custom = os.environ.get("LOCALMIND_VAULT_DIR", "").strip()
    if custom:
        return Path(custom).expanduser().resolve()
    return ROOT / "vault"


VAULT_DIR = _resolve_vault_dir()
FRONTEND_DIR = ROOT / "frontend"
FRONTEND_FILE = FRONTEND_DIR / "index.html"
FRONTEND_STYLES_FILE = FRONTEND_DIR / "styles.css"
FRONTEND_APP_JS_FILE = FRONTEND_DIR / "app.js"
EVAL_REPORT_FILE = ROOT / "eval_results" / "benchmark_report.json"
DATASET_STATS_FILE = ROOT / "data" / "dataset_stats.json"
DPO_PAIRS_FILE = ROOT / "data" / "dpo_pairs.jsonl"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
LOCAL_ORIGINS = frozenset({"localhost", "127.0.0.1", "::1"})
MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

app = FastAPI(title="LocalMind-SLM", version="2.0.0")


@app.middleware("http")
async def csrf_origin_guard(request: Request, call_next):
    if request.method not in MUTATING_METHODS:
        return await call_next(request)

    sec_fetch = (request.headers.get("sec-fetch-site") or "").lower()
    if sec_fetch == "cross-site":
        return JSONResponse(status_code=403, content={"detail": "Cross-site mutation blocked"})

    origin = request.headers.get("origin")
    host = (urlparse(origin).hostname or "").lower() if origin else ""
    if origin and host not in LOCAL_ORIGINS:
        return JSONResponse(status_code=403, content={"detail": "Non-local Origin blocked"})

    return await call_next(request)


vault = MarkdownVault(VAULT_DIR)
retriever = LocalHybridRetriever()
engine = LocalSLMEngine()
_index_lock = threading.RLock()


def refresh_index() -> list[dict[str, Any]]:
    with _index_lock:
        notes = vault.list_notes()
        retriever.index(notes)
        return notes


refresh_index()


class CreateNoteReq(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)
    content: str = Field(..., min_length=1)
    domain: str = "未分类"
    tags: list[str] = Field(default_factory=list)


class UpdateNoteReq(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)
    content: str = Field(..., min_length=1)
    domain: str | None = None
    tags: list[str] | None = None


class SaveCardReq(BaseModel):
    card: dict[str, Any]
    content: str | None = None


class ExtractReq(BaseModel):
    text: str = Field(..., min_length=10)
    mode: str = Field("finetuned", pattern="^(finetuned|base)$")
    save_to_filename: str | None = None
    allow_save_repaired: bool = False


class CompareReq(BaseModel):
    text: str = Field(..., min_length=10)


class ChatReq(BaseModel):
    question: str = Field(..., min_length=2)
    top_k: int = Field(3, ge=1, le=5)


def _format_vault_display_dir(vault_path: Path) -> str:
    if vault_path.is_relative_to(ROOT):
        return f"{vault_path.relative_to(ROOT).as_posix()}/"
    return str(vault_path)


def _iter_note_edges(
    note: dict[str, Any],
    active_retriever: LocalHybridRetriever,
    seen_pairs: set[tuple[str, str]],
) -> Iterator[dict[str, Any]]:
    hits = active_retriever.search(
        query=f"{note['title']} {' '.join(note['tags'])} {note['content'][:300]}",
        top_k=3,
        exclude_filename=note["filename"],
    )
    note_tags = set(note["tags"])
    for hit in hits:
        pair = (
            (note["filename"], hit["filename"])
            if note["filename"] <= hit["filename"]
            else (hit["filename"], note["filename"])
        )
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        shared_tags = sorted(note_tags & set(hit["tags"]))
        weight = round(min(1.0, hit["score"] + 0.15 * len(shared_tags)), 3)
        if weight < 0.03:
            continue
        yield {
            "source": pair[0],
            "target": pair[1],
            "weight": weight,
            "shared_tags": shared_tags,
            "matched_terms": list(hit.get("matched_terms") or []),
        }


def build_knowledge_graph(
    notes: list[dict[str, Any]],
    active_retriever: LocalHybridRetriever,
) -> dict[str, Any]:
    nodes = [
        {
            "id": n["filename"],
            "title": n["title"],
            "domain": n["domain"],
            "tags": n["tags"],
            "has_card": n["card"] is not None,
        }
        for n in notes
    ]
    seen_pairs: set[tuple[str, str]] = set()
    edges = [
        edge
        for note in notes
        for edge in _iter_note_edges(note, active_retriever, seen_pairs)
    ]
    return {"nodes": nodes, "edges": edges}


def _retrieve_enriched_notes(question: str, top_k: int) -> list[dict[str, Any]]:
    notes = refresh_index()
    hits = retriever.search(question, top_k=top_k)
    by_name = {n["filename"]: n for n in notes}
    return [
        {
            **by_name[h["filename"]],
            "score": h["score"],
            "snippet": h.get("snippet", ""),
            "matched_terms": list(h.get("matched_terms") or []),
        }
        for h in hits
        if h["filename"] in by_name
    ]


def format_sse(event_name: str, payload: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _iter_sse_frames(question: str, enriched: list[dict[str, Any]]) -> Iterator[str]:
    try:
        for event_name, payload in engine.stream_rag_chat(question, enriched, mode="base"):
            yield format_sse(event_name, payload)
    except Exception as exc:
        yield format_sse("error", {"error": str(exc)})


def _read_json_optional(path: Path) -> Any | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl_optional(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(FRONTEND_FILE)


@app.get("/styles.css")
def serve_styles() -> FileResponse:
    if not FRONTEND_STYLES_FILE.exists():
        raise HTTPException(status_code=404, detail="styles.css not found")
    return FileResponse(FRONTEND_STYLES_FILE, media_type="text/css")


@app.get("/app.js")
def serve_app_js() -> FileResponse:
    if not FRONTEND_APP_JS_FILE.exists():
        raise HTTPException(status_code=404, detail="app.js not found")
    return FileResponse(FRONTEND_APP_JS_FILE, media_type="application/javascript")


# 设计系统样式表（tokens.css / primitives.css）与 index.html 同目录存放。
app.mount("/design-system", StaticFiles(directory=FRONTEND_DIR / "design-system"), name="design-system")


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    notes = vault.list_notes()
    return {
        "app": "LocalMind-SLM",
        "version": "2.0.0",
        "privacy_mode": "local-offline",
        "hardware": f"Apple Silicon ({platform.machine()})",
        "base_model": engine.base_model or DEFAULT_BASE_MODEL,
        "mlx_available": engine.mlx_available(),
        "model_cached": engine.model_cached(),
        "lora_adapter_ready": engine.adapter_ready(),
        "loaded_mode": engine.loaded_mode,
        "vault_dir": _format_vault_display_dir(vault.vault_dir),
        "vault_path": str(vault.vault_dir),
        "custom_vault": vault.vault_dir != (ROOT / "vault"),
        "notes_count": len(notes),
        "eval_report_ready": EVAL_REPORT_FILE.exists(),
    }


@app.get("/api/notes")
def api_list_notes() -> dict[str, Any]:
    notes = refresh_index()
    return {"notes": notes}


@app.post("/api/notes")
def api_create_note(req: CreateNoteReq) -> dict[str, Any]:
    note = vault.save_note(
        title=req.title,
        content=req.content,
        domain=req.domain,
        tags=req.tags,
    )
    refresh_index()
    return {"note": note}


@app.put("/api/notes/{filename}")
def api_update_note(filename: str, req: UpdateNoteReq) -> dict[str, Any]:
    note = vault.update_note(
        filename=filename,
        title=req.title,
        content=req.content,
        domain=req.domain,
        tags=req.tags,
    )
    if not note:
        raise HTTPException(status_code=404, detail="Note not found")
    refresh_index()
    return {"note": note}


@app.put("/api/notes/{filename}/card")
def api_save_note_card(filename: str, req: SaveCardReq) -> dict[str, Any]:
    updated = vault.update_card(filename, req.card, content=req.content)
    if not updated:
        raise HTTPException(status_code=404, detail="Note not found")
    refresh_index()
    return {"note": updated}


@app.post("/api/upload")
async def api_upload_note(file: UploadFile = File(...)) -> dict[str, Any]:
    raw_name = Path(file.filename or "imported_note.md").name
    if not raw_name.lower().endswith((".md", ".txt")):
        raise HTTPException(status_code=400, detail="仅支持导入 .md 或 .txt 文本文件")

    content_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="上传文件超过 5MB 上限")

    meta, body = parse_markdown_frontmatter(decode_note_bytes(content_bytes))
    if not body.strip():
        raise HTTPException(status_code=400, detail="文件内容为空")

    norm = normalize_note_metadata(meta, fallback_title=Path(raw_name).stem)
    note = vault.save_note(
        title=norm["title"],
        content=body,
        domain=norm["domain"],
        tags=norm["tags"],
        card=norm["card"],
    )
    refresh_index()
    return {"note": note}


@app.delete("/api/notes/{filename}")
def api_delete_note(filename: str) -> dict[str, Any]:
    if not vault.delete_note(filename):
        raise HTTPException(status_code=404, detail="Note not found")
    refresh_index()
    return {"deleted": filename}


@app.get("/api/related/{filename}")
def api_related_notes(filename: str) -> dict[str, Any]:
    note = vault.get_note(filename)
    if not note:
        raise HTTPException(status_code=404, detail="Note not found")
    refresh_index()
    related = retriever.search(
        query=f"{note['title']} {note['content']}",
        top_k=3,
        exclude_filename=note["filename"],
    )
    return {"related": related}


@app.get("/api/graph")
def api_knowledge_graph() -> dict[str, Any]:
    """Compute local knowledge constellation graph (nodes + weighted similarity/tag edges)."""
    notes = refresh_index()
    return build_knowledge_graph(notes, retriever)


@app.post("/api/extract")
def api_extract(req: ExtractReq) -> dict[str, Any]:
    existing = vault.get_note(req.save_to_filename) if req.save_to_filename else None
    fallback_domain = existing["domain"] if existing else None

    try:
        result = engine.extract_card(
            req.text,
            mode=req.mode,
            fallback_domain=fallback_domain,
        )
    except EngineUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    should_persist_card = bool(
        req.save_to_filename and (not result["repaired"] or req.allow_save_repaired)
    )
    result["saved_to_vault"] = False
    if should_persist_card and req.save_to_filename:
        updated = vault.update_card(req.save_to_filename, result["card"], content=req.text)
        refresh_index()
        result["updated_note"] = updated
        result["saved_to_vault"] = updated is not None

    related = retriever.search(
        query=f"{result['card']['title']} {result['card']['summary']} {' '.join(result['card']['tags'])}",
        top_k=3,
        exclude_filename=req.save_to_filename,
    )
    result["related_notes"] = related
    return result


@app.post("/api/compare")
def api_compare(req: CompareReq) -> dict[str, Any]:
    """Live Base vs. Fine-Tuned LoRA Arena on any user-provided note."""
    try:
        return engine.compare_extract(req.text)
    except EngineUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/chat")
def api_chat(req: ChatReq) -> dict[str, Any]:
    enriched = _retrieve_enriched_notes(req.question, req.top_k)
    try:
        return engine.rag_chat(req.question, enriched, mode="base")
    except EngineUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/chat/stream")
def api_chat_stream(req: ChatReq) -> StreamingResponse:
    """Server-Sent Events streaming RAG endpoint with TTFT telemetry."""
    enriched = _retrieve_enriched_notes(req.question, req.top_k)
    return StreamingResponse(
        _iter_sse_frames(req.question, enriched),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/eval")
def api_eval() -> dict[str, Any]:
    return {
        "report": _read_json_optional(EVAL_REPORT_FILE),
        "dataset_stats": _read_json_optional(DATASET_STATS_FILE),
        "dpo_pairs": _read_jsonl_optional(DPO_PAIRS_FILE),
    }
