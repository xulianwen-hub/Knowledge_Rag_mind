from __future__ import annotations

from types import SimpleNamespace

from knowresearch.core.generation.answer_generator import Answer, NO_ANSWER_TEXT
from knowresearch.core.qa_engine import QAEngine, SERVICE_UNAVAILABLE_TEXT
from knowresearch.core.retrieval.citation import Citation
from knowresearch.core.schemas import Chunk


class _Retriever:
    def __init__(self, chunks=None, error=False):
        self.chunks = chunks or []
        self.error = error
        self.fulltext_store = SimpleNamespace(search=self._fallback)
        self.final_top_k = 10

    def retrieve(self, query):
        if self.error:
            raise RuntimeError("vector failed")
        return list(self.chunks)

    def _fallback(self, query, top_k):
        record = self.chunks[0]
        return [(record, 1.0)]

    @staticmethod
    def _to_chunk(record):
        return record


class _Reranker:
    def rerank(self, question, chunks, top_k=5):
        return chunks[:top_k]


class _Citations:
    def build(self, chunks):
        return [
            Citation(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                document_title="paper.pdf",
                index=index,
                content=chunk.content,
                page=chunk.page,
                block_type=chunk.metadata.get("block_type", ""),
                label=chunk.metadata.get("label", ""),
                asset_key=chunk.metadata.get("asset_key", ""),
            )
            for index, chunk in enumerate(chunks, start=1)
        ]


class _Generator:
    def __init__(self):
        self.llm = SimpleNamespace(generate=lambda prompt: "摘要")

    def generate(self, question, chunks, citations, history=None, summary=""):
        return Answer(text="答案 [1]", citations=citations)

    def stream(self, question, chunks, citations, history=None, summary=""):
        yield "答案 "
        yield "[1]"

    @staticmethod
    def _extract_used_citations(text, citations):
        return citations


class _Session:
    def __init__(self):
        self.saved = None

    def load_messages(self, session_id):
        return []

    def load_summary(self, session_id):
        return ""

    def save_messages(self, *args, **kwargs):
        self.saved = (args, kwargs)


class _Trace:
    def __init__(self):
        self.saved = []

    def save(self, trace):
        self.saved.append(trace)


def _engine(chunks, **kwargs):
    session = kwargs.pop("session_store", None)
    trace = kwargs.pop("trace_store", None)
    return QAEngine(
        retriever=kwargs.pop("retriever", _Retriever(chunks)),
        reranker=_Reranker(),
        citation_builder=_Citations(),
        answer_generator=_Generator(),
        embedding_provider=SimpleNamespace(dimension=2),
        session_store=session,
        trace_store=trace,
    )


class _VisualGenerator(_Generator):
    def __init__(self):
        super().__init__()
        self.vlm_provider = SimpleNamespace()
        self.visual_calls = 0

    def generate_visual(self, question, citations, images, history=None, summary=""):
        self.visual_calls += 1
        return Answer(
            text="视觉答案 [1]",
            citations=citations,
            usage={"total_tokens": 42},
        )


def _visual_chunk() -> Chunk:
    return Chunk(
        content="【表 1】表1 测试表格",
        metadata={
            "page": 5,
            "block_type": "table",
            "is_visual_anchor": True,
            "label": "表 1",
            "asset_key": "visual/1.png",
        },
    )


def _visual_engine():
    engine = _engine([_visual_chunk()])
    generator = _VisualGenerator()
    engine.answer_generator = generator
    engine.object_storage = SimpleNamespace(get=lambda key: b"png")
    return engine, generator


class _LabelStore:
    def __init__(self, records):
        self.records = records

    def find_visual_anchors(self, labels):
        wanted = set(labels)
        return [
            record
            for record in self.records
            if wanted.intersection(record.metadata.get("labels") or [])
        ]


class _LabelRetriever(_Retriever):
    def __init__(self, chunks, vector_store):
        super().__init__(chunks)
        self.vector_store = vector_store


def test_question_label_fetches_visual_anchor():
    text = Chunk(
        id="t1",
        content="论文给出了轴向力系数的定义。",
        metadata={"page": 14, "document_id": "d1"},
    )
    visual = Chunk(
        id="v1",
        content="【公式 (2-1)】公式文本：CA = ...",
        metadata={
            "page": 16,
            "document_id": "d1",
            "block_type": "formula",
            "is_visual_anchor": True,
            "label": "公式 (2-1)",
            "labels": ["formula:2-1"],
            "asset_key": "visual/formula.png",
        },
    )
    engine = _engine(
        [text],
        retriever=_LabelRetriever([text], _LabelStore([visual])),
    )
    generator = _VisualGenerator()
    engine.answer_generator = generator
    engine.object_storage = SimpleNamespace(get=lambda key: b"png")

    answer = engine.answer("公式 (2-1) 表示什么？")

    assert generator.visual_calls == 1
    assert any(
        citation.block_type == "formula" for citation in answer.citations
    )


def test_visual_evidence_uses_vlm():
    engine, generator = _visual_engine()
    answer = engine.answer("表1里有什么？")
    assert generator.visual_calls == 1
    assert answer.text == "视觉答案 [1]"


def test_visual_stream_emits_status_and_uses_vlm():
    engine, generator = _visual_engine()
    events = list(engine.answer_stream("表1里有什么？"))
    event_types = [event[0] for event in events]
    assert "status" in event_types
    assert events[-1][0] == "done"
    assert generator.visual_calls == 1


def test_answer_saves_citations_trace_and_session():
    chunk = Chunk(content="艇型优化目标是降低阻力", metadata={"page": 2})
    session, trace = _Session(), _Trace()
    answer = _engine(
        [chunk], session_store=session, trace_store=trace
    ).answer("优化目标是什么？", session_id="s1")
    assert answer.text == "答案 [1]"
    assert answer.citations[0].content == chunk.content
    assert trace.saved[0].metadata["top_chunks"][0]["page"] == 2
    assert trace.saved[0].metadata["status"] == "success"
    assert session.saved is not None


def test_no_evidence_returns_no_answer():
    trace = _Trace()
    answer = _engine([], trace_store=trace).answer("不存在的问题")
    assert answer.text == NO_ANSWER_TEXT
    assert trace.saved[0].metadata["status"] == "no_results"


def test_embedding_failure_falls_back_to_fulltext():
    chunk = Chunk(content="降级检索证据")
    retriever = _Retriever([chunk], error=True)
    answer = _engine([chunk], retriever=retriever).answer("问题")
    assert answer.text == "答案 [1]"


def test_stream_emits_done_with_citations():
    chunk = Chunk(content="证据")
    events = list(_engine([chunk]).answer_stream("问题"))
    assert events[0][0] == "meta"
    assert events[1][0] == "start"
    assert events[-1][0] == "done"
    assert events[-1][1]["citations"][0]["content"] == "证据"


def test_generation_failure_returns_service_fallback():
    class BrokenGenerator(_Generator):
        def generate(self, *args, **kwargs):
            raise RuntimeError("llm down")

    engine = _engine([Chunk(content="证据")])
    engine.answer_generator = BrokenGenerator()
    assert engine.answer("问题").text == SERVICE_UNAVAILABLE_TEXT
