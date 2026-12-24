"""纯 RAG FastAPI 服务。"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from knowresearch.core.observability import metrics


class ChatRequest(BaseModel):
    question: str
    session_id: str | None = None


def create_app(
    qa_engine: Any | None = None,
    trace_store: Any | None = None,
    ingestion_pipeline: Any | None = None,
    allow_lazy_production: bool = True,
    health_checks: dict | None = None,
    object_storage: Any | None = None,
) -> FastAPI:
    app = FastAPI(
        title="KnowResearch RAG API",
        version="0.2.0",
        description="科研文档解析、混合检索、重排、引用生成与 RAG 评估。",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.qa_engine = qa_engine
    app.state.trace_store = trace_store
    app.state.ingestion_pipeline = ingestion_pipeline
    app.state.allow_lazy_production = allow_lazy_production
    app.state.health_checks = health_checks or {}
    app.state.object_storage = object_storage

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        return JSONResponse(
            status_code=500,
            content={"error": "internal_error", "detail": str(exc)},
        )

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "services": {
                "qa_engine": app.state.qa_engine is not None,
                "trace_store": app.state.trace_store is not None,
                "ingestion_pipeline": app.state.ingestion_pipeline is not None,
            },
        }

    @app.get("/health/ready")
    def readiness():
        checks: dict[str, dict] = {}
        try:
            engine = _get_qa_engine(app)
            checks["qa_engine"] = {
                "ok": engine is not None,
                "error": "",
            }
        except Exception as exc:
            checks["qa_engine"] = {"ok": False, "error": str(exc)}
        for name, check in app.state.health_checks.items():
            try:
                checks[name] = {"ok": bool(check()), "error": ""}
            except Exception as exc:
                checks[name] = {"ok": False, "error": str(exc)}
        return {
            "status": "ok"
            if all(item["ok"] for item in checks.values())
            else "degraded",
            "checks": checks,
        }

    @app.get("/metrics")
    def get_metrics():
        return metrics.snapshot()

    @app.post("/chat")
    def chat(request: ChatRequest):
        answer = _get_qa_engine(app).answer(
            request.question,
            session_id=request.session_id,
        )
        return {
            "text": answer.text,
            "trace_id": answer.trace_id,
            "citations": [
                citation.model_dump(mode="json")
                for citation in answer.citations
            ],
        }

    @app.post("/chat/stream")
    def chat_stream(request: ChatRequest):
        engine = _get_qa_engine(app)

        def event_generator():
            try:
                for event_type, payload in engine.answer_stream(
                    request.question,
                    session_id=request.session_id,
                ):
                    data = {"type": event_type, **payload}
                    yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
            except Exception as exc:
                data = {"type": "error", "detail": str(exc)}
                yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/documents/upload")
    async def upload_document(file: UploadFile = File(...)):
        pipeline = _get_ingestion_pipeline(app)
        original_name = Path(file.filename or "upload.pdf").name
        with tempfile.TemporaryDirectory(prefix="knowresearch_upload_") as temp:
            temp_path = Path(temp) / original_name
            temp_path.write_bytes(await file.read())
            result = pipeline.ingest_file(str(temp_path), source_name=original_name)
        return {
            "file_path": result.file_path,
            "document_id": result.document_id,
            "section_count": result.section_count,
            "chunk_count": result.chunk_count,
            "visual_block_count": getattr(result, "visual_block_count", 0),
            "visual_page_count": getattr(result, "visual_page_count", 0),
            "skipped": result.skipped,
            "error": result.error,
        }

    @app.get("/documents")
    def list_documents():
        engine = _get_qa_engine(app)
        document_store = getattr(
            getattr(engine, "citation_builder", None),
            "document_store",
            None,
        )
        if document_store is None:
            return {"documents": []}
        documents = document_store.list_documents()
        return {
            "documents": [
                {
                    "id": document.id,
                    "file_name": document.file_name,
                    "file_type": document.file_type,
                    "total_pages": document.total_pages,
                    "visual_block_count": int(
                        document.metadata.get("visual_block_count", 0) or 0
                    ),
                    "visual_page_count": int(
                        document.metadata.get("visual_page_count", 0) or 0
                    ),
                    "source": document.source,
                    "created_at": document.created_at,
                }
                for document in documents
                if document.kind == "document"
            ]
        }

    @app.get("/visual-assets/{chunk_id}")
    def get_visual_asset(chunk_id: str):
        engine = _get_qa_engine(app)
        vector_store = getattr(
            getattr(engine, "retriever", None),
            "vector_store",
            None,
        )
        get_by_ids = getattr(vector_store, "get_by_ids", None)
        if not callable(get_by_ids):
            raise HTTPException(status_code=404, detail="视觉资产不存在")
        try:
            records = get_by_ids([chunk_id])
        except Exception:
            records = []
        if not records:
            raise HTTPException(status_code=404, detail="视觉资产不存在")
        asset_key = str(records[0].metadata.get("asset_key", ""))
        if not asset_key:
            raise HTTPException(status_code=404, detail="视觉资产不存在")
        try:
            data = _get_object_storage(app).get(asset_key)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="视觉资产不存在") from exc
        return Response(
            content=data,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @app.get("/traces/{trace_id}")
    def get_trace(trace_id: str):
        engine = _get_qa_engine(app)
        store = app.state.trace_store or getattr(engine, "trace_store", None)
        if store is None:
            raise HTTPException(status_code=503, detail="trace 存储未配置")
        trace = store.get(trace_id)
        if trace is None:
            raise HTTPException(status_code=404, detail="trace 不存在")
        return {
            "id": trace.id,
            "content": trace.content,
            "source": trace.source,
            "metadata": trace.metadata,
            "created_at": trace.created_at,
        }

    return app


def _get_qa_engine(app: FastAPI):
    if app.state.qa_engine is None:
        if not app.state.allow_lazy_production:
            raise HTTPException(status_code=503, detail="QAEngine 未配置")
        from knowresearch.bootstrap import build_production_qa_engine

        app.state.qa_engine = build_production_qa_engine()
    return app.state.qa_engine


def _get_object_storage(app: FastAPI):
    if app.state.object_storage is None:
        if not app.state.allow_lazy_production:
            raise HTTPException(status_code=503, detail="对象存储未配置")
        from knowresearch.bootstrap import build_object_storage

        app.state.object_storage = build_object_storage()
    return app.state.object_storage


def _get_ingestion_pipeline(app: FastAPI):
    if app.state.ingestion_pipeline is None:
        if not app.state.allow_lazy_production:
            raise HTTPException(status_code=503, detail="摄取流水线未配置")
        from knowresearch.bootstrap import build_production_ingest_pipeline

        app.state.ingestion_pipeline = build_production_ingest_pipeline()
    return app.state.ingestion_pipeline


def _production_health_checks() -> dict:
    def postgres() -> bool:
        from sqlalchemy import create_engine, text

        from knowresearch.config import settings

        engine = create_engine(settings.storage.postgres_url)
        try:
            with engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            return True
        finally:
            engine.dispose()

    def redis() -> bool:
        import redis as redis_lib

        from knowresearch.config import settings

        client = redis_lib.Redis.from_url(settings.storage.redis_url)
        return bool(client.ping())

    return {"postgres": postgres, "redis": redis}


app = create_app(health_checks=_production_health_checks())
