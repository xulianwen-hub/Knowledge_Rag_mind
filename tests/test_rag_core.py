"""纯 RAG 核心模型、端口与适配器测试。"""

from __future__ import annotations

from knowresearch.adapters import (
    BM25FullTextStore,
    InMemoryVectorStore,
    SQLiteDocumentStore,
)
from knowresearch.core.ports import (
    DocumentStorePort,
    EmbeddingProvider,
    FullTextStorePort,
    LLMProvider,
    ObjectStoragePort,
    RerankerProvider,
    SessionStorePort,
    TraceStorePort,
    VectorStorePort,
    VLMProvider,
)
from knowresearch.core.schemas import Chunk, Document, SectionBlock


def test_record_round_trip():
    document = Document(
        metadata={"file_name": "paper.pdf", "file_hash": "abc", "file_type": "pdf"}
    )
    restored = Document.model_validate(document.model_dump())
    assert restored.file_name == "paper.pdf"
    assert restored.file_hash == "abc"


def test_pure_rag_ports_are_exported():
    ports = {
        DocumentStorePort,
        EmbeddingProvider,
        FullTextStorePort,
        LLMProvider,
        ObjectStoragePort,
        RerankerProvider,
        SessionStorePort,
        TraceStorePort,
        VectorStorePort,
        VLMProvider,
    }
    assert len(ports) == 10


def test_sqlite_document_store_crud(tmp_path):
    store = SQLiteDocumentStore(str(tmp_path / "documents.db"))
    document = Document(
        metadata={"file_name": "paper.pdf", "file_hash": "hash-1", "file_type": "pdf"}
    )
    section = SectionBlock(
        content="固定总容积下优化艇型。",
        metadata={
            "document_id": document.id,
            "section_title": "优化",
            "page_start": 1,
            "page_end": 1,
        },
    )
    store.save_document(document)
    store.save_sections([section])
    assert store.get_document_by_hash("hash-1").id == document.id
    assert store.get_sections(document.id)[0].section_title == "优化"
    store.delete_document(document.id)
    assert store.get_document(document.id) is None


def test_in_memory_vector_and_bm25_stores():
    records = [
        Chunk(content="Myring 回转体阻力优化", metadata={"document_id": "d1"}),
        Chunk(content="PINN 流体仿真", metadata={"document_id": "d2"}),
    ]
    vector_store = InMemoryVectorStore(dimension=2)
    vector_store.add(records, [[1.0, 0.0], [0.0, 1.0]])
    assert vector_store.search([1.0, 0.0], top_k=1)[0][0].id == records[0].id
    assert [record.id for record in vector_store.get_by_ids([records[1].id])] == [
        records[1].id
    ]

    fulltext_store = BM25FullTextStore()
    fulltext_store.add(records)
    assert fulltext_store.search("Myring 阻力", top_k=1)[0][0].id == records[0].id
