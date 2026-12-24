from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
from streamlit.testing.v1 import AppTest

from frontend.api_client import KnowResearchApiClient


def test_api_client_uses_rag_routes():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/chat":
            return httpx.Response(200, json={"text": "答案", "citations": []})
        if request.url.path == "/documents":
            return httpx.Response(200, json={"documents": []})
        if request.url.path == "/metrics":
            return httpx.Response(200, json={"counters": {}, "histograms": {}})
        return httpx.Response(404)

    client = KnowResearchApiClient(
        base_url="http://test",
        transport=httpx.MockTransport(handler),
    )
    assert client.chat("问题", "session-1")["text"] == "答案"
    assert client.list_documents()["documents"] == []
    assert client.metrics()["counters"] == {}
    client.close()


def test_rag_overview_renders(monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            payload = {
                "/health/ready": {"status": "ok", "checks": {}},
                "/documents": {"documents": []},
                "/metrics": {
                    "counters": {"qa_requests_total": 0},
                    "histograms": {},
                },
            }.get(self.path, {})
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setenv("KNOWRESEARCH_API_URL", url)
        app_path = Path(__file__).resolve().parents[1] / "frontend" / "app.py"
        result = AppTest.from_file(str(app_path)).run(timeout=30)
        assert not result.exception
        assert result.radio[0].options == [
            "项目概览",
            "知识库",
            "RAG 问答",
            "运行指标",
        ]
    finally:
        server.shutdown()
        server.server_close()
