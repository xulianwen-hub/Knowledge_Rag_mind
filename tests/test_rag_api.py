from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from knowresearch.api.app import create_app
from knowresearch.core.generation.answer_generator import Answer
from knowresearch.core.schemas import Record


class _Engine:
    def answer(self, question, session_id=None):
        return Answer(
            text="有证据的回答 [1]",
            citations=[],
            trace_id="trace-1",
        )

    def answer_stream(self, question, session_id=None):
        yield ("meta", {"trace_id": "trace-1"})
        yield ("delta", {"text": "回答"})
        yield ("done", {"text": "回答", "citations": []})


class _Pipeline:
    def __init__(self):
        self.path = ""

    def ingest_file(self, path, source_name=None):
        self.path = path
        return SimpleNamespace(
            file_path=path,
            document_id="doc-1",
            section_count=2,
            chunk_count=3,
            skipped=False,
            error="",
        )


class _TraceStore:
    def get(self, trace_id):
        return Record(
            id=trace_id,
            kind="trace",
            content="问题",
            metadata={"status": "success"},
        )


def test_chat_stream_upload_and_trace_routes():
    pipeline = _Pipeline()
    app = create_app(
        qa_engine=_Engine(),
        ingestion_pipeline=pipeline,
        trace_store=_TraceStore(),
        allow_lazy_production=False,
    )
    client = TestClient(app)
    assert client.post("/chat", json={"question": "问题"}).json()["trace_id"] == "trace-1"
    assert "data: " in client.post(
        "/chat/stream", json={"question": "问题"}
    ).text
    uploaded = client.post(
        "/documents/upload",
        files={"file": ("paper.pdf", b"pdf", "application/pdf")},
    )
    assert uploaded.json()["chunk_count"] == 3
    assert Path(pipeline.path).name == "paper.pdf"
    assert client.get("/traces/trace-1").json()["metadata"]["status"] == "success"


class _VisualStore:
    def get_by_ids(self, record_ids):
        return [
            Record(
                id="v1",
                kind="chunk",
                metadata={"asset_key": "visual/1.png"},
            )
        ]


class _VisualEngine(_Engine):
    def __init__(self):
        self.retriever = SimpleNamespace(vector_store=_VisualStore())


def test_visual_asset_route():
    app = create_app(
        qa_engine=_VisualEngine(),
        object_storage=SimpleNamespace(get=lambda key: b"png"),
        allow_lazy_production=False,
    )
    response = TestClient(app).get("/visual-assets/v1")
    assert response.status_code == 200
    assert response.content == b"png"
    assert response.headers["content-type"].startswith("image/png")


def test_removed_non_rag_routes_are_not_exposed():
    app = create_app(
        qa_engine=_Engine(),
        allow_lazy_production=False,
    )
    client = TestClient(app)
    for path in ("/tools", "/memory/candidates", "/skills", "/feedback"):
        assert client.get(path).status_code == 404


def test_readiness_reports_lazy_engine_failure():
    app = create_app(allow_lazy_production=False)
    response = TestClient(app).get("/health/ready")
    assert response.json()["status"] == "degraded"
