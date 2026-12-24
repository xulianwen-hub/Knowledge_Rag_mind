"""VLMProvider 适配器：OpenAI 兼容的多模态接口（默认 Qwen/DashScope）。"""

from __future__ import annotations

from typing import Any

from openai import OpenAI

from knowresearch.config import settings
from knowresearch.core.ports import VLMProvider


class QwenVLM(VLMProvider):
    """基于 OpenAI 兼容多模态端点的视觉语言模型适配器。"""

    def __init__(self) -> None:
        if not settings.vlm.api_key:
            raise ValueError("缺少 VLM_API_KEY 配置")
        self._client = OpenAI(
            api_key=settings.vlm.api_key,
            base_url=settings.vlm.base_url,
        )
        self._model = settings.vlm.model
        self.last_usage: dict = {}

    @property
    def model(self) -> str:
        return self._model

    def generate_with_messages(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.last_usage = usage.model_dump()
        else:
            self.last_usage = {}
        return response.choices[0].message.content or ""
