"""基于检索证据调用 LLM 并提取实际使用的引用。"""

from __future__ import annotations

import re
from typing import Iterator

from pydantic import BaseModel, Field

from knowresearch.core.generation.prompt import build_messages, build_visual_messages
from knowresearch.core.ports import LLMProvider, VLMProvider
from knowresearch.core.retrieval.citation import Citation


NO_ANSWER_TEXT = "未找到相关内容，无法回答这个问题。"
_CITATION_PATTERN = re.compile(r"\[(\d+)\]")


class Answer(BaseModel):
    """问答接口返回的答案。"""

    text: str
    citations: list[Citation]
    trace_id: str = ""
    usage: dict = Field(default_factory=dict)


class AnswerGenerator:
    """根据检索到的引用生成带来源的回答。"""

    def __init__(
        self,
        llm: LLMProvider,
        temperature: float = 0.3,
        max_tokens: int = 2048,
        max_chunk_chars: int = 500,
        vlm_provider: VLMProvider | None = None,
    ) -> None:
        self.llm = llm
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_chunk_chars = max_chunk_chars
        self.vlm_provider = vlm_provider

    def generate(
        self,
        question: str,
        chunks: list,
        citations: list[Citation],
        history: list[dict[str, str]] | None = None,
        summary: str = "",
    ) -> Answer:
        if not citations:
            return Answer(text=NO_ANSWER_TEXT, citations=[])
        messages = build_messages(
            question,
            citations,
            max_chunk_chars=self.max_chunk_chars,
            history=history,
            summary=summary,
        )
        raw_text = self.llm.generate_with_messages(
            messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return Answer(
            text=raw_text,
            citations=self._extract_used_citations(raw_text, citations),
            usage=getattr(self.llm, "last_usage", {}) or {},
        )

    def generate_visual(
        self,
        question: str,
        citations: list[Citation],
        images: list[dict],
        history: list[dict[str, str]] | None = None,
        summary: str = "",
    ) -> Answer:
        if not citations:
            return Answer(text=NO_ANSWER_TEXT, citations=[])
        if self.vlm_provider is None:
            return self.generate(
                question,
                [],
                citations,
                history=history,
                summary=summary,
            )
        messages = build_visual_messages(
            question,
            citations,
            images,
            max_chunk_chars=self.max_chunk_chars,
            history=history,
            summary=summary,
        )
        raw_text = self.vlm_provider.generate_with_messages(
            messages,
            temperature=0.2,
            max_tokens=self.max_tokens,
        )
        return Answer(
            text=raw_text,
            citations=self._extract_used_citations(raw_text, citations),
            usage=getattr(self.vlm_provider, "last_usage", {}) or {},
        )

    def stream(
        self,
        question: str,
        chunks: list,
        citations: list[Citation],
        history: list[dict[str, str]] | None = None,
        summary: str = "",
    ) -> Iterator[str]:
        if not citations:
            yield NO_ANSWER_TEXT
            return
        messages = build_messages(
            question,
            citations,
            max_chunk_chars=self.max_chunk_chars,
            history=history,
            summary=summary,
        )
        yield from self.llm.stream_with_messages(
            messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

    @staticmethod
    def _extract_used_citations(
        text: str,
        all_citations: list[Citation],
    ) -> list[Citation]:
        matches = _CITATION_PATTERN.findall(text)
        if not matches:
            return all_citations
        indices = {
            int(match)
            for match in matches
            if 1 <= int(match) <= len(all_citations)
        }
        if not indices:
            return all_citations
        return [citation for citation in all_citations if citation.index in indices]
