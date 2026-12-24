"""为已入库的 PDF 文档补建视觉锚点（不重新切分/重嵌正文）。

用途：将历史索引升级为懒视觉检索，不删除、不改写已有正文 chunk。
已经包含 visual anchor 的文档会跳过，可重复运行。
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from knowresearch.bootstrap import (
    build_embedding,
    build_object_storage,
    build_production_document_store,
    build_production_vector_store,
)
from knowresearch.ingestion.visuals import extract_visual_chunks

ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="补建历史文档的视觉锚点")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    doc_store = build_production_document_store()
    vector_store = build_production_vector_store()
    object_storage = build_object_storage()
    embedding = build_embedding()

    existing_visual_docs = {
        record.metadata.get("document_id")
        for record in vector_store.list_all()
        if record.metadata.get("is_visual_anchor")
    }
    documents = [
        document
        for document in doc_store.list_documents()
        if document.file_name.lower().endswith(".pdf")
        and document.id not in existing_visual_docs
    ]
    if args.limit is not None:
        documents = documents[: args.limit]

    print(
        f"documents to backfill: {len(documents)} "
        f"(existing visual docs skipped: {len(existing_visual_docs)})",
        flush=True,
    )
    total_blocks = 0
    total_pages = 0
    processed = 0
    failed = 0

    for index, document in enumerate(documents, start=1):
        pdf_path = ROOT / "data" / "processed" / document.file_name
        if not pdf_path.exists():
            print(f"[{index}/{len(documents)}] SKIP missing {document.file_name}", flush=True)
            continue
        started = time.time()
        try:
            sections = doc_store.get_sections(document.id)
            extraction = extract_visual_chunks(str(pdf_path), document, sections)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            logger.warning("视觉抽取失败 %s: %s", document.file_name, exc)
            print(f"[{index}/{len(documents)}] ERROR {document.file_name}: {exc}", flush=True)
            continue
        if not extraction.chunks:
            print(
                f"[{index}/{len(documents)}] empty {document.file_name} "
                f"({round(time.time() - started, 1)}s)",
                flush=True,
            )
            continue
        if args.dry_run:
            total_blocks += len(extraction.chunks)
            total_pages += len(extraction.page_images)
            print(
                f"[{index}/{len(documents)}] DRY {document.file_name}: "
                f"{len(extraction.chunks)} blocks, {len(extraction.page_images)} pages",
                flush=True,
            )
            continue
        try:
            for asset_key, data in extraction.page_images.items():
                object_storage.put(asset_key, data)
            embeddings = embedding.embed_documents(
                [chunk.content for chunk in extraction.chunks]
            )
            vector_store.add(extraction.chunks, embeddings)
            document.metadata["visual_block_count"] = len(extraction.chunks)
            document.metadata["visual_page_count"] = len(extraction.page_images)
            doc_store.save_document(document)
            processed += 1
            total_blocks += len(extraction.chunks)
            total_pages += len(extraction.page_images)
            print(
                f"[{index}/{len(documents)}] OK {document.file_name}: "
                f"{len(extraction.chunks)} blocks, {len(extraction.page_images)} pages "
                f"({round(time.time() - started, 1)}s)",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            failed += 1
            logger.warning("视觉块入库失败 %s: %s", document.file_name, exc)
            print(f"[{index}/{len(documents)}] ERROR {document.file_name}: {exc}", flush=True)

    print(
        f"done: processed={processed} failed={failed} "
        f"visual_blocks={total_blocks} pages={total_pages}",
        flush=True,
    )


if __name__ == "__main__":
    main()
