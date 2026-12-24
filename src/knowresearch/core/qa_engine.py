"""纯 RAG 问答引擎：检索 → 重排 → 引用 → 生成。"""

from __future__ import annotations

import base64
import logging
import time
import uuid

from knowresearch.core.generation.answer_generator import (
    NO_ANSWER_TEXT,
    Answer,
    AnswerGenerator,
)
from knowresearch.core.observability import metrics
from knowresearch.core.ports import (
    EmbeddingProvider,
    FullTextStorePort,
    ObjectStoragePort,
    SessionStorePort,
    TraceStorePort,
    VectorStorePort,
)
from knowresearch.core.retrieval.citation import CitationBuilder
from knowresearch.core.retrieval.reranker import Reranker
from knowresearch.core.retrieval.retriever import Retriever
from knowresearch.core.schemas import Chunk, Record
from knowresearch.ingestion.visuals import extract_label_keys


logger = logging.getLogger(__name__)

SERVICE_UNAVAILABLE_TEXT = "服务暂时不可用，请稍后重试。"
CONTEXT_TOKEN_BUDGET = 4000
MAX_HISTORY_MESSAGES = 20
DEFAULT_TTL_SECONDS = 3600
MAX_VISUAL_EVIDENCE = 3
SUMMARY_PROMPT = (
    "请将以下对话历史压缩成简洁摘要，保留问题、结论和约束，控制在 200 字内。\n"
    "【已有摘要】\n{old_summary}\n\n【新增对话】\n{overflow}\n\n"
    "请输出合并后的摘要："
)


class QAEngine:
    """纯 RAG 问答闭环及其多轮会话支持。"""

    def __init__(
        self,
        retriever: Retriever,
        reranker: Reranker,
        citation_builder: CitationBuilder,
        answer_generator: AnswerGenerator,
        embedding_provider: EmbeddingProvider,
        context_token_budget: int = CONTEXT_TOKEN_BUDGET,
        session_store: SessionStorePort | None = None,
        trace_store: TraceStorePort | None = None,
        max_history_messages: int = MAX_HISTORY_MESSAGES,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        object_storage: ObjectStoragePort | None = None,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.citation_builder = citation_builder
        self.answer_generator = answer_generator
        self.embedding_provider = embedding_provider
        self.context_token_budget = context_token_budget
        self.session_store = session_store
        self.trace_store = trace_store
        self.max_history_messages = max_history_messages
        self.ttl_seconds = ttl_seconds
        self.object_storage = object_storage

    def answer(
        self,
        question: str,
        session_id: str | None = None,
    ) -> Answer:
        trace_id = uuid.uuid4().hex
        started_at = time.perf_counter()
        history, summary = self._load_history(session_id)
        candidates: list[Chunk] = []
        top_chunks: list[Chunk] = []
        citations: list = []
        timings: dict[str, float] = {}

        try:
            retrieve_started = time.perf_counter()
            candidates = self._retrieve(question)
            timings["retrieve_ms"] = self._elapsed_ms(retrieve_started)
            if not candidates:
                answer = Answer(
                    text=NO_ANSWER_TEXT,
                    citations=[],
                    trace_id=trace_id,
                )
                self._finish(
                    trace_id,
                    question,
                    answer.text,
                    "no_results",
                    session_id,
                    history,
                    summary,
                    candidates,
                    top_chunks,
                    citations,
                    timings,
                    started_at,
                )
                return answer

            rerank_started = time.perf_counter()
            top_chunks = self._apply_context_budget(
                self._rerank(question, candidates)
            )
            top_chunks = self._expand_visual_chunks(top_chunks, question)
            timings["rerank_ms"] = self._elapsed_ms(rerank_started)
            citations = self.citation_builder.build(top_chunks)
            image_items = self._collect_image_items(citations)

            generate_started = time.perf_counter()
            answer = self._generate(
                question,
                top_chunks,
                citations,
                history,
                summary,
                trace_id,
                image_items,
            )
            timings["generate_ms"] = self._elapsed_ms(generate_started)
            status = "success"
            if answer.text == SERVICE_UNAVAILABLE_TEXT:
                status = "llm_fallback"
            elif answer.text == NO_ANSWER_TEXT:
                status = "no_answer"
            self._finish(
                trace_id,
                question,
                answer.text,
                status,
                session_id,
                history,
                summary,
                candidates,
                top_chunks,
                citations,
                timings,
                started_at,
                llm_usage=answer.usage,
            )
            return answer
        except Exception as exc:
            logger.exception("[trace_id=%s] RAG 问答失败: %s", trace_id, exc)
            answer = Answer(
                text=SERVICE_UNAVAILABLE_TEXT,
                citations=[],
                trace_id=trace_id,
            )
            self._finish(
                trace_id,
                question,
                answer.text,
                "error",
                session_id,
                history,
                summary,
                candidates,
                top_chunks,
                citations,
                timings,
                started_at,
                error=str(exc),
            )
            return answer

    def answer_stream(self, question: str, session_id: str | None = None):
        """以 meta/start/delta/done/error 事件返回流式问答。"""
        trace_id = uuid.uuid4().hex
        started_at = time.perf_counter()
        yield ("meta", {"trace_id": trace_id})
        history, summary = self._load_history(session_id)
        candidates: list[Chunk] = []
        top_chunks: list[Chunk] = []
        citations: list = []
        timings: dict[str, float] = {}

        try:
            retrieve_started = time.perf_counter()
            candidates = self._retrieve(question)
            timings["retrieve_ms"] = self._elapsed_ms(retrieve_started)
            if not candidates:
                yield ("delta", {"text": NO_ANSWER_TEXT})
                self._finish(
                    trace_id,
                    question,
                    NO_ANSWER_TEXT,
                    "no_results",
                    session_id,
                    history,
                    summary,
                    candidates,
                    top_chunks,
                    citations,
                    timings,
                    started_at,
                )
                yield ("done", {"text": NO_ANSWER_TEXT, "citations": []})
                return

            rerank_started = time.perf_counter()
            top_chunks = self._apply_context_budget(
                self._rerank(question, candidates)
            )
            top_chunks = self._expand_visual_chunks(top_chunks, question)
            timings["rerank_ms"] = self._elapsed_ms(rerank_started)
            citations = self.citation_builder.build(top_chunks)
            image_items = self._collect_image_items(citations)
            yield ("start", {})

            parts: list[str] = []
            used_citations = citations
            llm_usage: dict | None = None
            generate_started = time.perf_counter()
            visual_used = False
            if image_items and getattr(self.answer_generator, "vlm_provider", None):
                visual_used = True
                yield ("status", {"text": "正在读取图表证据…"})
                try:
                    visual_answer = self.answer_generator.generate_visual(
                        question,
                        citations,
                        image_items,
                        history=history,
                        summary=summary,
                    )
                    parts.append(visual_answer.text)
                    used_citations = visual_answer.citations
                    llm_usage = visual_answer.usage
                    if visual_answer.text:
                        yield ("delta", {"text": visual_answer.text})
                except Exception as exc:
                    logger.warning("VLM 生成失败，回退文本模型: %s", exc)
                    visual_used = False
                    parts = []
            if not visual_used:
                try:
                    for delta in self.answer_generator.stream(
                        question,
                        top_chunks,
                        citations,
                        history=history,
                        summary=summary,
                    ):
                        parts.append(delta)
                        yield ("delta", {"text": delta})
                except Exception as exc:
                    logger.warning("LLM 流式生成失败: %s", exc)
                    if not parts:
                        parts.append(SERVICE_UNAVAILABLE_TEXT)
                        yield ("delta", {"text": SERVICE_UNAVAILABLE_TEXT})
                used_citations = self.answer_generator._extract_used_citations(
                    "".join(parts), citations
                )
            timings["generate_ms"] = self._elapsed_ms(generate_started)

            text = "".join(parts) or NO_ANSWER_TEXT
            if not parts:
                yield ("delta", {"text": text})
            status = "success"
            if text == SERVICE_UNAVAILABLE_TEXT:
                status = "llm_fallback"
            elif text == NO_ANSWER_TEXT:
                status = "no_answer"
            self._finish(
                trace_id,
                question,
                text,
                status,
                session_id,
                history,
                summary,
                candidates,
                top_chunks,
                used_citations,
                timings,
                started_at,
                llm_usage=llm_usage,
            )
            yield (
                "done",
                {
                    "text": text,
                    "citations": [
                        citation.model_dump(mode="json")
                        for citation in used_citations
                    ],
                },
            )
        except Exception as exc:
            logger.exception("[trace_id=%s] 流式 RAG 问答失败: %s", trace_id, exc)
            yield ("error", {"detail": str(exc)})

    def _load_history(
        self, session_id: str | None
    ) -> tuple[list[dict[str, str]], str]:
        if not session_id or self.session_store is None:
            return [], ""
        try:
            return (
                self.session_store.load_messages(session_id),
                self.session_store.load_summary(session_id),
            )
        except Exception as exc:
            logger.warning("加载会话历史失败: %s", exc)
            return [], ""

    def _save_session(
        self,
        session_id: str | None,
        question: str,
        answer_text: str,
        history: list[dict[str, str]],
        summary: str,
    ) -> None:
        if not session_id or self.session_store is None:
            return
        try:
            messages = [
                *history,
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer_text},
            ]
            if len(messages) > self.max_history_messages:
                overflow = messages[: -self.max_history_messages]
                messages = messages[-self.max_history_messages :]
                summary = self._summarize_overflow(summary, overflow)
            self.session_store.save_messages(
                session_id,
                messages,
                ttl_seconds=self.ttl_seconds,
                summary=summary,
            )
        except Exception as exc:
            logger.warning("保存会话历史失败: %s", exc)

    def _summarize_overflow(
        self,
        old_summary: str,
        overflow: list[dict[str, str]],
    ) -> str:
        overflow_text = "\n".join(
            f"{message['role']}: {message['content']}"
            for message in overflow
        )
        try:
            return self.answer_generator.llm.generate(
                SUMMARY_PROMPT.format(
                    old_summary=old_summary or "（无）",
                    overflow=overflow_text,
                )
            ).strip()
        except Exception as exc:
            logger.warning("生成会话摘要失败: %s", exc)
            return old_summary

    def _finish(
        self,
        trace_id: str,
        question: str,
        answer_text: str,
        status: str,
        session_id: str | None,
        history: list[dict[str, str]],
        summary: str,
        candidates: list[Chunk],
        top_chunks: list[Chunk],
        citations: list,
        timings: dict[str, float],
        started_at: float,
        *,
        llm_usage: dict | None = None,
        error: str = "",
    ) -> None:
        self._save_session(
            session_id, question, answer_text, history, summary
        )
        duration_ms = round((time.perf_counter() - started_at) * 1000, 2)
        metrics.increment("qa_requests_total")
        metrics.increment(f"qa_status_{status}_total")
        metrics.observe("qa_latency_ms", duration_ms)
        for name, elapsed in timings.items():
            metrics.observe(f"qa_{name}", elapsed)
        total_tokens = (llm_usage or {}).get("total_tokens")
        if total_tokens is not None:
            metrics.observe("llm_tokens", float(total_tokens))
        if self.trace_store is None:
            return
        try:
            trace = Record(
                id=trace_id,
                kind="trace",
                content=question,
                source=session_id or "",
                metadata={
                    "trace_id": trace_id,
                    "session_id": session_id or "",
                    "status": status,
                    "question": question,
                    "answer": answer_text,
                    "stage_timings": timings,
                    "llm_usage": llm_usage or {},
                    "candidate_count": len(candidates),
                    "candidate_chunk_ids": [chunk.id for chunk in candidates],
                    "top_chunk_count": len(top_chunks),
                    "top_chunks": [
                        {
                            "chunk_id": chunk.id,
                            "document_id": chunk.document_id,
                            "section_id": chunk.section_id,
                            "page": chunk.page,
                            "content": chunk.content,
                            "block_type": chunk.metadata.get("block_type", "text"),
                            "label": chunk.metadata.get("label", ""),
                            "asset_key": chunk.metadata.get("asset_key", ""),
                        }
                        for chunk in top_chunks
                    ],
                    "citations": [
                        citation.model_dump(mode="json")
                        for citation in citations
                    ],
                    "duration_ms": duration_ms,
                    "error": error,
                },
            )
            self.trace_store.save(trace)
        except Exception as exc:
            logger.warning("保存 trace 失败: %s", exc)

    def _retrieve(self, question: str) -> list[Chunk]:
        try:
            return self.retriever.retrieve(question)
        except Exception as exc:
            logger.warning("混合检索失败，降级纯全文: %s", exc)
            try:
                results = self.retriever.fulltext_store.search(
                    question, top_k=self.retriever.final_top_k
                )
                return [
                    chunk
                    for record, _ in results
                    if (chunk := self.retriever._to_chunk(record)) is not None
                ]
            except Exception as fallback_exc:
                logger.warning("纯全文检索也失败: %s", fallback_exc)
                return []

    def _rerank(self, question: str, candidates: list[Chunk]) -> list[Chunk]:
        try:
            return self.reranker.rerank(question, candidates, top_k=5)
        except Exception as exc:
            logger.warning("重排失败，跳过: %s", exc)
            return candidates[:5]

    def _apply_context_budget(self, chunks: list[Chunk]) -> list[Chunk]:
        max_chars = self.context_token_budget * 2
        kept: list[Chunk] = []
        used = 0
        for chunk in chunks:
            if used + len(chunk.content) > max_chars:
                break
            kept.append(chunk)
            used += len(chunk.content)
        return kept

    @staticmethod
    def _is_visual_chunk(chunk: Chunk) -> bool:
        return bool(chunk.metadata.get("is_visual_anchor")) or (
            chunk.metadata.get("block_type") in {"figure", "table", "formula"}
        )

    def _expand_visual_chunks(
        self, chunks: list[Chunk], question: str = ""
    ) -> list[Chunk]:
        """展开正文 chunk 关联的视觉锚点，并限制送入上下文的视觉块数量。"""
        existing_visuals = [
            chunk for chunk in chunks if self._is_visual_chunk(chunk)
        ]
        text_chunks = [
            chunk for chunk in chunks if not self._is_visual_chunk(chunk)
        ]
        vector_store = getattr(self.retriever, "vector_store", None)

        selected_visuals: list[Chunk] = []
        seen_visuals: set[str] = set()

        def remember(chunk: Chunk) -> None:
            if len(selected_visuals) >= MAX_VISUAL_EVIDENCE:
                return
            if not self._is_visual_chunk(chunk):
                return
            if chunk.id in seen_visuals:
                return
            seen_visuals.add(chunk.id)
            selected_visuals.append(chunk)

        # 1) 问题中显式提到图/表/公式编号时，按标签直接找视觉锚点
        label_keys = extract_label_keys(question)
        finder = getattr(vector_store, "find_visual_anchors", None)
        if label_keys and callable(finder):
            try:
                records = finder(list(label_keys))
            except Exception as exc:  # noqa: BLE001
                logger.warning("按标签查找视觉块失败: %s", exc)
                records = []
            top_doc_ids = {chunk.document_id for chunk in chunks}
            preferred = [
                record
                for record in records
                if record.metadata.get("document_id") in top_doc_ids
            ]
            for record in (preferred or records):
                if len(selected_visuals) >= MAX_VISUAL_EVIDENCE:
                    break
                try:
                    remember(Chunk(**record.model_dump()))
                except Exception:  # noqa: BLE001
                    continue

        # 2) 检索直接命中的视觉锚点
        for chunk in existing_visuals:
            remember(chunk)

        # 3) 正文 chunk 中引用的视觉锚点
        linked_ids: list[str] = []
        for chunk in chunks:
            for visual_id in chunk.metadata.get("linked_visual_ids") or []:
                if visual_id not in seen_visuals and visual_id not in linked_ids:
                    linked_ids.append(visual_id)
        get_by_ids = getattr(vector_store, "get_by_ids", None)
        if linked_ids and callable(get_by_ids) and len(selected_visuals) < MAX_VISUAL_EVIDENCE:
            try:
                records = get_by_ids(linked_ids)
            except Exception as exc:  # noqa: BLE001
                logger.warning("读取关联视觉块失败: %s", exc)
                records = []
            for record in records:
                if len(selected_visuals) >= MAX_VISUAL_EVIDENCE:
                    break
                try:
                    remember(Chunk(**record.model_dump()))
                except Exception:  # noqa: BLE001
                    continue

        if not selected_visuals:
            return chunks
        return [*text_chunks, *selected_visuals]

    def _collect_image_items(self, citations: list) -> list[dict]:
        """从引用中收集视觉证据图片，按 asset_key 去重并转成 data URL。"""
        if self.object_storage is None:
            return []
        if getattr(self.answer_generator, "vlm_provider", None) is None:
            return []
        grouped: dict[str, dict] = {}
        for citation in citations:
            block_type = getattr(citation, "block_type", "")
            asset_key = getattr(citation, "asset_key", "")
            if block_type not in {"figure", "table", "formula"} or not asset_key:
                continue
            item = grouped.get(asset_key)
            if item is None:
                try:
                    data = self.object_storage.get(asset_key)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("读取视觉资产失败 %s: %s", asset_key, exc)
                    continue
                item = {
                    "data_url": "data:image/png;base64,"
                    + base64.b64encode(data).decode("ascii"),
                    "citation_indices": [],
                    "caption": getattr(citation, "label", "") or block_type,
                }
                grouped[asset_key] = item
            item["citation_indices"].append(citation.index)
        return list(grouped.values())[:MAX_VISUAL_EVIDENCE]

    def _generate(
        self,
        question: str,
        chunks: list[Chunk],
        citations: list,
        history: list[dict[str, str]],
        summary: str,
        trace_id: str,
        image_items: list[dict] | None = None,
    ) -> Answer:
        try:
            if image_items and getattr(
                self.answer_generator, "vlm_provider", None
            ) is not None:
                try:
                    answer = self.answer_generator.generate_visual(
                        question,
                        citations,
                        image_items,
                        history=history,
                        summary=summary,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("VLM 生成失败，回退文本模型: %s", exc)
                    answer = self.answer_generator.generate(
                        question,
                        chunks,
                        citations,
                        history=history,
                        summary=summary,
                    )
            else:
                answer = self.answer_generator.generate(
                    question,
                    chunks,
                    citations,
                    history=history,
                    summary=summary,
                )
            answer.trace_id = trace_id
            if not answer.text.strip():
                return Answer(
                    text=NO_ANSWER_TEXT,
                    citations=[],
                    trace_id=trace_id,
                )
            return answer
        except Exception as exc:
            logger.warning("生成失败，返回降级文案: %s", exc)
            return Answer(
                text=SERVICE_UNAVAILABLE_TEXT,
                citations=[],
                trace_id=trace_id,
            )

    @staticmethod
    def _elapsed_ms(started_at: float) -> float:
        return round((time.perf_counter() - started_at) * 1000, 2)
