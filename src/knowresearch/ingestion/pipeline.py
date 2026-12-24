"""纯文本 RAG 摄取流水线：解析 → 切块 → 向量与全文索引。"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

from knowresearch.core.ports import (
    DocumentStorePort,
    EmbeddingProvider,
    FullTextStorePort,
    ObjectStoragePort,
    VectorStorePort,
)
from knowresearch.ingestion.chunker import Chunker
from knowresearch.ingestion.parsers import PDFParser, WordParser
from knowresearch.ingestion.visuals import extract_visual_chunks, link_visual_chunks


logger = logging.getLogger(__name__)


@dataclass
class IngestResult:
    """单文件摄取结果。"""

    file_path: str
    document_id: str
    section_count: int
    chunk_count: int
    visual_block_count: int = 0
    visual_page_count: int = 0
    skipped: bool = False
    error: str = ""


@dataclass
class IngestSummary:
    """批量摄取结果。"""

    total: int = 0
    success: int = 0
    skipped: int = 0
    failed: int = 0
    results: list[IngestResult] = field(default_factory=list)


class IngestPipeline:
    """将 PDF / Word 文本解析并写入文档、向量和全文索引。"""

    SUPPORTED_EXTENSIONS = {".pdf", ".docx"}

    def __init__(
        self,
        document_store: DocumentStorePort,
        vector_store: VectorStorePort,
        fulltext_store: FullTextStorePort,
        object_storage: ObjectStoragePort,
        embedding_provider: EmbeddingProvider,
        chunker: Chunker | None = None,
    ) -> None:
        self.document_store = document_store
        self.vector_store = vector_store
        self.fulltext_store = fulltext_store
        self.object_storage = object_storage
        self.embedding_provider = embedding_provider
        self.chunker = chunker or Chunker()
        self._parsers = {
            ".pdf": PDFParser(),
            ".docx": WordParser(),
        }

    def ingest_directory(self, dir_path: str, limit: int | None = None) -> IngestSummary:
        """批量摄取目录下的支持文件。"""
        summary = IngestSummary()
        paths: list[str] = []
        for root, _, files in os.walk(dir_path):
            for file_name in sorted(files):
                if os.path.splitext(file_name)[1].lower() in self.SUPPORTED_EXTENSIONS:
                    paths.append(os.path.join(root, file_name))
        if limit is not None:
            paths = paths[: max(0, limit)]

        for file_path in paths:
            result = self.ingest_file(file_path)
            summary.results.append(result)
            summary.total += 1
            if result.skipped:
                summary.skipped += 1
            elif result.error:
                summary.failed += 1
            else:
                summary.success += 1
        return summary

    def ingest_file(
        self,
        file_path: str,
        source_name: str | None = None,
    ) -> IngestResult:
        """摄取单个文件。文档写入失败时返回结构化错误。"""
        extension = os.path.splitext(file_path)[1].lower()
        parser = self._parsers.get(extension)
        if parser is None:
            return self._error_result(file_path, f"不支持的文件类型: {extension}")

        document = None
        chunks = []
        visual_chunks = []
        page_images: dict[str, bytes] = {}
        visual_page_keys: list[str] = []
        object_key = ""
        try:
            document, sections = parser.parse(file_path)
            if source_name:
                document.source = source_name
                for section in sections:
                    section.source = source_name
            existing = self.document_store.get_document_by_hash(document.file_hash)
            if existing is not None:
                return IngestResult(
                    file_path=file_path,
                    document_id=existing.id,
                    section_count=0,
                    chunk_count=0,
                    skipped=True,
                )

            text_chunks = list(self.chunker.chunk_sections(sections))
            if extension == ".pdf":
                try:
                    extraction = extract_visual_chunks(
                        file_path, document, sections
                    )
                    visual_chunks = extraction.chunks
                    page_images = extraction.page_images
                    link_visual_chunks(text_chunks, visual_chunks)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("视觉块抽取失败，降级为纯文本: %s", exc)
                    visual_chunks = []
                    page_images = {}
            chunks = [*text_chunks, *visual_chunks]
            if source_name:
                for chunk in chunks:
                    chunk.source = source_name
            if visual_chunks:
                document.metadata["visual_block_count"] = len(visual_chunks)
                document.metadata["visual_page_count"] = len(page_images)
            self.document_store.save_document(document)
            self.document_store.save_sections(sections)
            object_key = f"{document.file_hash}/{document.file_name}"
            with open(file_path, "rb") as source:
                self.object_storage.put(object_key, source.read())
            for asset_key, data in page_images.items():
                visual_page_keys.append(asset_key)
                self.object_storage.put(asset_key, data)

            if chunks:
                embeddings = self.embedding_provider.embed_documents(
                    [chunk.content for chunk in chunks]
                )
                self.vector_store.add(chunks, embeddings)
            self.fulltext_store.add(chunks)

            return IngestResult(
                file_path=file_path,
                document_id=document.id,
                section_count=len(sections),
                chunk_count=len(chunks),
                visual_block_count=len(visual_chunks),
                visual_page_count=len(page_images),
            )
        except Exception as exc:
            self._rollback(
                document,
                chunks,
                object_key,
                visual_page_keys,
            )
            return self._error_result(file_path, str(exc))

    def _rollback(
        self,
        document,
        chunks: list,
        object_key: str,
        page_image_keys: list[str] | None = None,
    ) -> None:
        """尽最大努力撤销失败摄取产生的部分写入。"""
        if document is None:
            return
        chunk_ids = [chunk.id for chunk in chunks]
        operations = [
            lambda: self.vector_store.delete(chunk_ids),
            lambda: self.fulltext_store.delete(chunk_ids),
            lambda: self.document_store.delete_document(document.id),
            lambda: self.object_storage.delete(object_key),
        ]
        for key in page_image_keys or []:
            operations.append(
                lambda key=key: self.object_storage.delete(key)
            )
        for operation in operations:
            try:
                operation()
            except Exception:
                continue

    @staticmethod
    def _error_result(file_path: str, error: str) -> IngestResult:
        return IngestResult(
            file_path=file_path,
            document_id="",
            section_count=0,
            chunk_count=0,
            error=error,
        )
