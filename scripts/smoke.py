"""不依赖 Docker 和外部 API 的纯 RAG 离线冒烟验证。"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path


def main() -> None:
    os.environ["DEMO_MODE"] = "1"
    os.environ.setdefault("EMBEDDING_MODEL_NAME", "mock")
    os.environ.setdefault("RERANKER_MODEL_NAME", "mock")

    from knowresearch.adapters import (
        BM25FullTextStore,
        InMemoryVectorStore,
        LocalObjectStorage,
        SQLiteDocumentStore,
    )
    from knowresearch.bootstrap import (
        build_embedding,
        build_ingest_pipeline,
        build_qa_engine,
        build_reranker,
        resolve_project_path,
    )
    from knowresearch.config import settings

    source_dir = resolve_project_path(settings.data.processed_dir)
    documents = sorted(
        path
        for path in source_dir.iterdir()
        if path.suffix.lower() in {".pdf", ".docx"}
    )
    if not documents:
        raise SystemExit(f"没有可测试文档: {source_dir}")

    temp_dir = Path(tempfile.mkdtemp(prefix="knowresearch_rag_smoke_"))
    try:
        embedding = build_embedding()
        vector_store = InMemoryVectorStore(dimension=embedding.dimension)
        fulltext_store = BM25FullTextStore()
        document_store = SQLiteDocumentStore(str(temp_dir / "rag.db"))
        pipeline = build_ingest_pipeline(
            document_store=document_store,
            vector_store=vector_store,
            fulltext_store=fulltext_store,
            object_storage=LocalObjectStorage(str(temp_dir / "files")),
            embedding_provider=embedding,
        )
        result = pipeline.ingest_file(str(documents[0]))
        if result.error or result.chunk_count == 0:
            raise RuntimeError(f"ingestion failed: {result.error}")

        engine = build_qa_engine(
            vector_store=vector_store,
            fulltext_store=fulltext_store,
            document_store=document_store,
            embedding_provider=embedding,
            reranker_provider=build_reranker(),
        )
        answer = engine.answer("请概括这份资料的主要结论。")
        if not answer.text or not answer.citations:
            raise RuntimeError("RAG answer did not include evidence")
        print(
            f"OK document={documents[0].name} chunks={result.chunk_count} "
            f"citations={len(answer.citations)} trace_id={answer.trace_id}"
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
