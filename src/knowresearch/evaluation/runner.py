"""评估运行器。"""

from __future__ import annotations

import math
import time
from typing import Callable

from knowresearch.core.generation.answer_generator import NO_ANSWER_TEXT
from knowresearch.core.qa_engine import SERVICE_UNAVAILABLE_TEXT
from knowresearch.core.schemas import EvalCase
from knowresearch.evaluation.judge import LLMJudge
from knowresearch.evaluation.report import CaseMetrics, EvaluationReport


class EvaluationRunner:
    def __init__(
        self,
        qa_engine,
        trace_store=None,
        judge: LLMJudge | None = None,
        top_k: int = 5,
        progress_callback: Callable[[int, int], None] | None = None,
    ):
        self.qa_engine = qa_engine
        self.trace_store = trace_store
        self.judge = judge
        self.top_k = top_k
        self.progress_callback = progress_callback

    def run(self, cases: list[EvalCase]) -> EvaluationReport:
        case_metrics: list[CaseMetrics] = []
        for index, case in enumerate(cases, start=1):
            case_metrics.append(self.run_case(case))
            if self.progress_callback:
                self.progress_callback(index, len(cases))

        answerable = [m for m in case_metrics if m.should_answer]
        unanswerable = [m for m in case_metrics if not m.should_answer]
        latencies = [m.latency_ms for m in case_metrics]
        text_latencies = [
            m.latency_ms for m in case_metrics if not m.uses_visual
        ]
        visual_latencies = [
            m.latency_ms for m in case_metrics if m.uses_visual
        ]

        report = EvaluationReport(
            total=len(case_metrics),
            answerable=len(answerable),
            unanswerable=len(unanswerable),
            hit_rate=_mean([1.0 if m.hit else 0.0 for m in answerable]),
            recall_at_k=_mean([m.recall for m in answerable]),
            mrr=_mean([m.reciprocal_rank for m in answerable]),
            ndcg_at_10=_mean([m.ndcg for m in answerable]),
            citation_accuracy=_mean([m.citation_accuracy for m in answerable]),
            citation_coverage=_mean([m.citation_coverage for m in answerable]),
            chunk_recall=_optional_mean([m.chunk_recall for m in case_metrics]),
            page_recall=_optional_mean([m.page_recall for m in case_metrics]),
            no_answer_accuracy=_mean(
                [1.0 if m.no_answer_correct else 0.0 for m in unanswerable]
            ),
            failure_rate=_mean([1.0 if m.failure else 0.0 for m in case_metrics]),
            avg_latency_ms=_mean(latencies),
            p95_latency_ms=_percentile(latencies, 95),
            text_p95_latency_ms=_percentile(text_latencies, 95),
            visual_p95_latency_ms=(
                _percentile(visual_latencies, 95)
                if visual_latencies
                else None
            ),
            visual_case_count=len(visual_latencies),
            faithfulness=_optional_mean([m.faithfulness for m in case_metrics]),
            relevancy=_optional_mean([m.relevancy for m in case_metrics]),
            cases=case_metrics,
        )
        return report

    def run_case(self, case: EvalCase) -> CaseMetrics:
        started_at = time.perf_counter()
        answer = None
        failure = False
        error = ""
        session_id = f"eval-{case.id}"
        # 同一评估题会在多次运行间复用 session_id；先清理旧历史，
        # 避免上一轮回答进入本轮上下文，污染单轮评估。
        session_store = getattr(self.qa_engine, "session_store", None)
        if session_store is not None:
            try:
                session_store.delete_session(session_id)
            except Exception:
                pass
        try:
            answer = self.qa_engine.answer(
                case.question,
                session_id=session_id,
            )
            failure = answer.text == SERVICE_UNAVAILABLE_TEXT
        except Exception as e:
            failure = True
            error = str(e)

        latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
        retrieved_titles: list[str] = []
        trace_citations: list[dict] = []
        answer_text = ""
        if answer is not None:
            answer_text = answer.text
            retrieved_titles = list(
                dict.fromkeys(
                    citation.document_title
                    for citation in answer.citations
                    if citation.document_title
                )
            )
            if self.trace_store is not None and answer.trace_id:
                trace = self.trace_store.get(answer.trace_id)
                if trace is not None:
                    latency_ms = float(trace.metadata.get("duration_ms", latency_ms))
                    citations = trace.metadata.get("citations")
                    if isinstance(citations, list):
                        trace_citations = citations

        expected = case.expected_document_titles
        retrieved_top = retrieved_titles[: self.top_k]
        matched = [title for title in expected if title in retrieved_top]

        hit = bool(matched) if case.should_answer else False
        recall = len(matched) / len(expected) if expected else 0.0
        reciprocal_rank = _reciprocal_rank(expected, retrieved_top)
        ndcg = _ndcg(expected, retrieved_top, k=10)
        citation_accuracy = (
            len([title for title in retrieved_titles if title in expected])
            / len(retrieved_titles)
            if retrieved_titles and case.should_answer
            else 0.0
        )
        citation_coverage = recall
        chunk_recall, page_recall = _evidence_recall(
            case, answer, trace_citations
        )
        no_answer_correct = (
            not case.should_answer and _is_no_answer(answer_text)
        )
        evidence_pool = trace_citations
        if not evidence_pool and answer is not None:
            evidence_pool = [
                citation.model_dump() for citation in answer.citations
            ]
        uses_visual = any(
            item.get("block_type") in _VISUAL_BLOCK_TYPES
            for item in evidence_pool
        )

        faithfulness = None
        relevancy = None
        if self.judge is not None and case.should_answer and not failure and answer is not None:
            score = self.judge.score(case.question, answer_text, expected)
            faithfulness = score.faithfulness
            relevancy = score.relevancy

        return CaseMetrics(
            id=case.id,
            question=case.question,
            category=case.category,
            should_answer=case.should_answer,
            answered=bool(answer_text) and not _is_no_answer(answer_text),
            failure=failure,
            expected_titles=expected,
            retrieved_titles=retrieved_titles,
            hit=hit,
            recall=recall,
            reciprocal_rank=reciprocal_rank,
            ndcg=ndcg,
            citation_accuracy=citation_accuracy,
            citation_coverage=citation_coverage,
            chunk_recall=chunk_recall,
            page_recall=page_recall,
            no_answer_correct=no_answer_correct,
            latency_ms=latency_ms,
            uses_visual=uses_visual,
            faithfulness=faithfulness,
            relevancy=relevancy,
            error=error,
        )


NO_ANSWER_MARKER = "未找到相关内容"
_VISUAL_BLOCK_TYPES = {"figure", "table", "formula"}


def _evidence_recall(case: EvalCase, answer, trace_citations: list[dict]):
    """计算证据 chunk 与证据页的召回率。

    优先使用 trace 中实际送入生成阶段的 citations；没有 trace 时退回
    Answer.citations。没有任何 expected_evidence 的样本返回 (None, None)。
    """
    expected = case.expected_evidence
    if not case.should_answer or not expected or answer is None:
        return None, None

    if trace_citations:
        pool = trace_citations
    else:
        pool = [citation.model_dump() for citation in answer.citations]

    chunk_hits = 0
    page_hits = 0
    for evidence in expected:
        chunk_match = False
        page_match = False
        for item in pool:
            if item.get("document_title") != evidence.document_title:
                continue
            content = item.get("content") or ""
            if evidence.chunk_id and item.get("chunk_id") == evidence.chunk_id:
                chunk_match = True
            if evidence.quote and _quote_in_content(content, evidence.quote):
                chunk_match = True
            if evidence.page and item.get("page") == evidence.page:
                page_match = True
        chunk_hits += int(chunk_match)
        page_hits += int(page_match)

    total = len(expected)
    return (
        round(chunk_hits / total, 4),
        round(page_hits / total, 4),
    )


def _quote_in_content(content: str, quote: str) -> bool:
    if quote in content:
        return True
    return "".join(quote.split()) in "".join(content.split())


def _is_no_answer(text: str) -> bool:
    """判断回答是否属于拒答。

    Prompt 要求模型直接回答「未找到相关内容」，模型往往会在此基础上补充一句
    说明，因此这里按拒答前缀识别，而不是只接受与 NO_ANSWER_TEXT 完全相等。
    """
    normalized = text.strip()
    return normalized == NO_ANSWER_TEXT or normalized.startswith(NO_ANSWER_MARKER)


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / len(values), 4)


def _optional_mean(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return _mean(present) if present else None


def _percentile(values: list[float], percentile: int) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(percentile / 100 * len(ordered)) - 1)
    return round(ordered[index], 2)


def _reciprocal_rank(expected: list[str], retrieved: list[str]) -> float:
    for rank, title in enumerate(retrieved, start=1):
        if title in expected:
            return round(1.0 / rank, 4)
    return 0.0


def _ndcg(expected: list[str], retrieved: list[str], k: int) -> float:
    if not expected:
        return 0.0
    dcg = 0.0
    for index, title in enumerate(retrieved[:k], start=1):
        if title in expected:
            dcg += 1.0 / math.log2(index + 1)
    ideal_hits = min(len(expected), k)
    idcg = sum(1.0 / math.log2(index + 1) for index in range(1, ideal_hits + 1))
    return round(dcg / idcg, 4) if idcg else 0.0
