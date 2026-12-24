"""不依赖 Docker 和外部 API 的纯 RAG 离线冒烟验证。

默认使用仓库内置的 data/samples/sample_paper.pdf；
也可以用 --path 指定任意 PDF / Word 或包含文档的目录。
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAMPLE = PROJECT_ROOT / "data" / "samples" / "sample_paper.pdf"
SUPPORTED_EXTENSIONS = {".pdf", ".docx"}
QUESTION = "What is the main contribution of this sample paper?"


def _resolve_document(path: Path) -> Path:
    if path.is_dir():
        documents = sorted(
            item
            for item in path.iterdir()
            if item.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not documents:
            raise SystemExit(f"目录里没有可测试文档: {path}")
        return documents[0]
    if not path.is_file():
        raise SystemExit(f"找不到文档: {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="离线冒烟验证纯 RAG 链路")
    parser.add_argument(
        "--path",
        default=str(DEFAULT_SAMPLE),
        help="待验证的 PDF / Word 文件或目录，默认使用内置示例",
    )
    args = parser.parse_args()
    source = _resolve_document(Path(args.path))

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
    )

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
        result = pipeline.ingest_file(str(source))
        if result.error or result.chunk_count == 0:
            raise RuntimeError(f"ingestion failed: {result.error}")
        if source.resolve() == DEFAULT_SAMPLE.resolve() and result.visual_block_count == 0:
            raise RuntimeError("内置示例未抽取到图/表/公式视觉块")

        engine = build_qa_engine(
            vector_store=vector_store,
            fulltext_store=fulltext_store,
            document_store=document_store,
            embedding_provider=embedding,
            reranker_provider=build_reranker(),
        )
        answer = engine.answer(QUESTION)
        if not answer.text or not answer.citations:
            raise RuntimeError("RAG answer did not include evidence")
        print(
            f"OK document={source.name} chunks={result.chunk_count} "
            f"visual_blocks={result.visual_block_count} "
            f"citations={len(answer.citations)} trace_id={answer.trace_id}"
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
