"""Frontend API client for the pure RAG service."""

from __future__ import annotations

import json
from typing import Iterator

import httpx


class ApiError(RuntimeError):
    """API request failed."""


class KnowResearchApiClient:
    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        timeout_seconds: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout_seconds,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def health(self) -> dict:
        return self._request("GET", "/health")

    def readiness(self) -> dict:
        return self._request("GET", "/health/ready")

    def metrics(self) -> dict:
        return self._request("GET", "/metrics")

    def chat(self, question: str, session_id: str | None = None) -> dict:
        return self._request(
            "POST",
            "/chat",
            json={"question": question, "session_id": session_id},
        )

    def chat_stream(
        self,
        question: str,
        session_id: str | None = None,
    ) -> Iterator[dict]:
        with self._client.stream(
            "POST",
            "/chat/stream",
            json={"question": question, "session_id": session_id},
        ) as response:
            self._raise_for_status(response)
            for line in response.iter_lines():
                if line.startswith("data: "):
                    yield json.loads(line[6:])

    def upload_document(self, filename: str, content: bytes) -> dict:
        return self._request(
            "POST",
            "/documents/upload",
            files={"file": (filename, content)},
        )

    def list_documents(self) -> dict:
        return self._request("GET", "/documents")

    def get_trace(self, trace_id: str) -> dict:
        return self._request("GET", f"/traces/{trace_id}")

    def _request(self, method: str, path: str, **kwargs) -> dict:
        try:
            response = self._client.request(method, path, **kwargs)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as exc:
            raise self._api_error(exc) from exc

    def _raise_for_status(self, response: httpx.Response) -> None:
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise self._api_error(exc) from exc

    @staticmethod
    def _api_error(exc: httpx.HTTPError) -> ApiError:
        if isinstance(exc, httpx.HTTPStatusError):
            try:
                detail = exc.response.json().get("detail", "")
            except Exception:
                detail = exc.response.text
            return ApiError(f"HTTP {exc.response.status_code}: {detail}")
        return ApiError(f"请求失败: {exc}")
