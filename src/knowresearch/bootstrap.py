"""纯 RAG 应用装配入口。"""

from __future__ import annotations

from pathlib import Path

from knowresearch.adapters import (
    BM25FullTextStore,
    CachedEmbeddingProvider,
    DeepSeekLLM,
    DemoLLM,
    LocalBGEZhEmbedding,
    LocalBGEReranker,
    LocalObjectStorage,
    MockEmbedding,
    MockReranker,
    PostgresDocumentStore,
    PostgresTraceStore,
    PostgresVectorStore,
    QwenVLM,
    RedisSessionStore,
    SQLiteDocumentStore,
)
from knowresearch.config import settings
from knowresearch.core.generation.answer_generator import AnswerGenerator
from knowresearch.core.ports import (
    DocumentStorePort,
    EmbeddingProvider,
    FullTextStorePort,
    LLMProvider,
    ObjectStoragePort,
    RerankerProvider,
    VectorStorePort,
    VLMProvider,
)
from knowresearch.core.qa_engine import QAEngine
from knowresearch.core.retrieval.citation import CitationBuilder
from knowresearch.core.retrieval.reranker import Reranker
from knowresearch.core.retrieval.retriever import Retriever
from knowresearch.ingestion.pipeline import IngestPipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_project_path(path_value: str | Path) -> Path:
    """把相对配置解析为项目根目录下的绝对路径。"""
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def sqlite_db_path(database_url: str | None = None) -> Path:
    """解析 sqlite:/// URL，供轻量存储适配器使用。"""
    url = database_url or settings.storage.database_url
    prefix = "sqlite:///"
    if url.startswith(prefix):
        return resolve_project_path(url[len(prefix) :])
    return Path(url)


def build_embedding() -> EmbeddingProvider:
    if settings.app.demo_mode:
        return CachedEmbeddingProvider(MockEmbedding())
    return CachedEmbeddingProvider(
        LocalBGEZhEmbedding(
            model_name=settings.embedding.model_name,
            model_dir=str(resolve_project_path(settings.embedding.model_dir)),
        )
    )


def build_reranker() -> RerankerProvider:
    if settings.app.demo_mode:
        return MockReranker()
    return LocalBGEReranker(
        model_name=settings.reranker.model_name,
        model_dir=str(resolve_project_path(settings.reranker.model_dir)),
    )


def build_llm() -> LLMProvider:
    if settings.app.demo_mode:
        return DemoLLM()
    if not settings.llm.api_key:
        raise ValueError(
            "缺少 DEEPSEEK_API_KEY 配置；离线演示请设置 DEMO_MODE=true"
        )
    return DeepSeekLLM()


def build_vlm() -> VLMProvider | None:
    """构建可选的视觉语言模型；未配置 VLM_API_KEY 时返回 None。"""
    if settings.app.demo_mode:
        return None
    if not settings.vlm.api_key:
        return None
    return QwenVLM()


def build_document_store(db_path: str | None = None) -> DocumentStorePort:
    return SQLiteDocumentStore(str(Path(db_path) if db_path else sqlite_db_path()))


def build_production_document_store() -> PostgresDocumentStore:
    return PostgresDocumentStore(settings.storage.postgres_url)


def build_production_trace_store() -> PostgresTraceStore:
    return PostgresTraceStore(settings.storage.postgres_url)


def build_object_storage(base_dir: str | None = None) -> ObjectStoragePort:
    directory = resolve_project_path(
        base_dir or settings.storage.file_storage_dir
    )
    return LocalObjectStorage(str(directory))


def build_production_vector_store(
    dimension: int | None = None,
) -> PostgresVectorStore:
    if dimension is None:
        dimension = 384 if settings.app.demo_mode else settings.embedding.dimension
    table_name = "chunk_vectors_demo" if settings.app.demo_mode else "chunk_vectors"
    return PostgresVectorStore(
        settings.storage.postgres_url,
        dimension=dimension,
        table_name=table_name,
    )


def build_redis_session_store() -> RedisSessionStore:
    return RedisSessionStore(settings.storage.redis_url)


def build_production_fulltext_store(
    vector_store: VectorStorePort | None = None,
) -> FullTextStorePort:
    """BM25 是内存索引，启动时从向量表重建。"""
    store = BM25FullTextStore()
    source = vector_store or build_production_vector_store()
    list_all = getattr(source, "list_all", None)
    if callable(list_all):
        store.add(list_all())
    return store


def build_ingest_pipeline(
    document_store: DocumentStorePort,
    vector_store: VectorStorePort,
    fulltext_store: FullTextStorePort,
    object_storage: ObjectStoragePort,
    embedding_provider: EmbeddingProvider | None = None,
) -> IngestPipeline:
    return IngestPipeline(
        document_store=document_store,
        vector_store=vector_store,
        fulltext_store=fulltext_store,
        object_storage=object_storage,
        embedding_provider=embedding_provider or build_embedding(),
    )


def build_qa_engine(
    vector_store: VectorStorePort,
    fulltext_store: FullTextStorePort,
    document_store: DocumentStorePort,
    embedding_provider: EmbeddingProvider | None = None,
    reranker_provider: RerankerProvider | None = None,
    llm_provider: LLMProvider | None = None,
    session_store=None,
    trace_store=None,
    vlm_provider: VLMProvider | None = None,
    object_storage: ObjectStoragePort | None = None,
) -> QAEngine:
    embedding = embedding_provider or build_embedding()
    return QAEngine(
        retriever=Retriever(vector_store, fulltext_store, embedding),
        reranker=Reranker(reranker_provider or build_reranker()),
        citation_builder=CitationBuilder(document_store),
        answer_generator=AnswerGenerator(
            llm_provider or build_llm(),
            vlm_provider=vlm_provider,
        ),
        embedding_provider=embedding,
        session_store=session_store,
        trace_store=trace_store,
        object_storage=object_storage,
    )


def build_production_ingest_pipeline() -> IngestPipeline:
    vector_store = build_production_vector_store()
    return build_ingest_pipeline(
        document_store=build_production_document_store(),
        vector_store=vector_store,
        fulltext_store=build_production_fulltext_store(vector_store),
        object_storage=build_object_storage(),
    )


def build_production_qa_engine() -> QAEngine:
    document_store = build_production_document_store()
    vector_store = build_production_vector_store()
    return build_qa_engine(
        vector_store=vector_store,
        fulltext_store=build_production_fulltext_store(vector_store),
        document_store=document_store,
        session_store=build_redis_session_store(),
        trace_store=build_production_trace_store(),
        vlm_provider=build_vlm(),
        object_storage=build_object_storage(),
    )
