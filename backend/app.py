"""FastAPI routes for vault storage, card extraction, graph, and local RAG."""

from __future__ import annotations

import json
import platform
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.retriever import LocalHybridRetriever
from backend.slm_engine import DEFAULT_BASE_MODEL, LocalSLMEngine
from backend.vault import MarkdownVault, parse_markdown_frontmatter

ROOT = Path(__file__).resolve().parent.parent
VAULT_DIR = ROOT / "vault"
FRONTEND_FILE = ROOT / "frontend" / "index.html"
FRONTEND_DIR = ROOT / "frontend"
EVAL_REPORT_FILE = ROOT / "eval_results" / "benchmark_report.json"
DATASET_STATS_FILE = ROOT / "data" / "dataset_stats.json"
DPO_PAIRS_FILE = ROOT / "data" / "dpo_pairs.jsonl"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
LOCAL_ORIGINS = {"localhost", "127.0.0.1", "::1"}

app = FastAPI(title="LocalMind-SLM", version="2.0.0")


@app.middleware("http")
async def csrf_origin_guard(request: Request, call_next):
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        sec_fetch = (request.headers.get("sec-fetch-site") or "").lower()
        if sec_fetch == "cross-site":
            return JSONResponse(status_code=403, content={"detail": "Cross-site mutation blocked"})
        origin = request.headers.get("origin")
        if origin:
            host = (urlparse(origin).hostname or "").lower()
            if host not in LOCAL_ORIGINS:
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
    tags: list[str] = []


class UpdateNoteReq(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)
    content: str = Field(..., min_length=1)
    domain: str | None = None
    tags: list[str] | None = None


class ExtractReq(BaseModel):
    text: str = Field(..., min_length=10)
    mode: str = Field("finetuned", pattern="^(finetuned|base)$")
    save_to_filename: str | None = None


class CompareReq(BaseModel):
    text: str = Field(..., min_length=10)


class ChatReq(BaseModel):
    question: str = Field(..., min_length=2)
    top_k: int = Field(3, ge=1, le=5)


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(FRONTEND_FILE)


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
        "base_model": DEFAULT_BASE_MODEL,
        "lora_adapter_ready": engine.adapter_ready(),
        "vault_dir": "vault/",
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


@app.post("/api/upload")
async def api_upload_note(file: UploadFile = File(...)) -> dict[str, Any]:
    raw_name = Path(file.filename or "imported_note.md").name
    if not raw_name.lower().endswith((".md", ".txt")):
        raise HTTPException(status_code=400, detail="仅支持导入 .md 或 .txt 文本文件")
    content_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="上传文件超过 5MB 上限")
    try:
        text = content_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content_bytes.decode("gb18030", errors="replace")
    meta, body = parse_markdown_frontmatter(text)
    if not body.strip():
        raise HTTPException(status_code=400, detail="文件内容为空")
    title = str(meta.get("title") or Path(raw_name).stem)
    domain = str(meta.get("domain") or "未分类")
    raw_tags = meta.get("tags")
    tags = [str(t) for t in raw_tags] if isinstance(raw_tags, list) else []
    card = meta.get("card") if isinstance(meta.get("card"), dict) else None
    note = vault.save_note(title=title, content=body, domain=domain, tags=tags, card=card)
    refresh_index()
    return {"note": note}


@app.delete("/api/notes/{filename}")
def api_delete_note(filename: str) -> dict[str, Any]:
    ok = vault.delete_note(filename)
    if not ok:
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

    edges: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for n in notes:
        hits = retriever.search(
            query=f"{n['title']} {' '.join(n['tags'])} {n['content'][:300]}",
            top_k=3,
            exclude_filename=n["filename"],
        )
        n_tags = set(n["tags"])
        for h in hits:
            pair = tuple(sorted((n["filename"], h["filename"])))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            shared_tags = sorted(n_tags & set(h["tags"]))
            weight = round(min(1.0, h["score"] + 0.15 * len(shared_tags)), 3)
            if weight >= 0.03:
                edges.append(
                    {
                        "source": pair[0],
                        "target": pair[1],
                        "weight": weight,
                        "shared_tags": shared_tags,
                    }
                )

    return {"nodes": nodes, "edges": edges}


@app.post("/api/extract")
def api_extract(req: ExtractReq) -> dict[str, Any]:
    result = engine.extract_card(req.text, mode=req.mode)
    if req.save_to_filename:
        updated = vault.update_card(req.save_to_filename, result["card"], content=req.text)
        refresh_index()
        result["updated_note"] = updated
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
    return engine.compare_extract(req.text)


@app.post("/api/chat")
def api_chat(req: ChatReq) -> dict[str, Any]:
    notes = refresh_index()
    hits = retriever.search(req.question, top_k=req.top_k)
    by_name = {n["filename"]: n for n in notes}
    enriched = [
        {**by_name[h["filename"]], "score": h["score"]}
        for h in hits
        if h["filename"] in by_name
    ]
    return engine.rag_chat(req.question, enriched, mode="base")


@app.post("/api/chat/stream")
def api_chat_stream(req: ChatReq) -> StreamingResponse:
    """Server-Sent Events streaming RAG endpoint with TTFT telemetry."""
    notes = refresh_index()
    hits = retriever.search(req.question, top_k=req.top_k)
    by_name = {n["filename"]: n for n in notes}
    enriched = [
        {**by_name[h["filename"]], "score": h["score"]}
        for h in hits
        if h["filename"] in by_name
    ]

    def event_stream():
        try:
            for event_name, payload in engine.stream_rag_chat(req.question, enriched, mode="base"):
                yield f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        except Exception as exc:
            err_payload = {"error": str(exc)}
            yield f"event: error\ndata: {json.dumps(err_payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/eval")
def api_eval() -> dict[str, Any]:
    report = (
        json.loads(EVAL_REPORT_FILE.read_text(encoding="utf-8"))
        if EVAL_REPORT_FILE.exists()
        else None
    )
    dataset_stats = (
        json.loads(DATASET_STATS_FILE.read_text(encoding="utf-8"))
        if DATASET_STATS_FILE.exists()
        else None
    )
    dpo_pairs = []
    if DPO_PAIRS_FILE.exists():
        for line in DPO_PAIRS_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                dpo_pairs.append(json.loads(line))
    return {
        "report": report,
        "dataset_stats": dataset_stats,
        "dpo_pairs": dpo_pairs,
    }
