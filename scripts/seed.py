"""把一批科研文档写入纯 RAG 知识库。"""

from __future__ import annotations

import argparse
from pathlib import Path

from knowresearch.bootstrap import (
    build_production_ingest_pipeline,
    resolve_project_path,
)
from knowresearch.config import settings


def main() -> None:
    parser = argparse.ArgumentParser(description="导入纯 RAG 演示文档")
    parser.add_argument(
        "--path",
        default=str(resolve_project_path(settings.data.processed_dir)),
    )
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument(
        "--all",
        action="store_true",
        help="导入目录下全部文档（忽略 --limit），用于重建评估语料",
    )
    args = parser.parse_args()

    directory = Path(args.path)
    if not directory.is_dir():
        raise SystemExit(f"目录不存在: {directory}")
    pipeline = build_production_ingest_pipeline()
    limit = None if args.all else args.limit
    summary = pipeline.ingest_directory(str(directory), limit=limit)
    for result in summary.results:
        name = Path(result.file_path).name
        if result.error:
            print(f"FAILED {name}: {result.error}")
        elif result.skipped:
            print(f"SKIP   {name}")
        else:
            print(
                f"OK     {name}: sections={result.section_count} "
                f"chunks={result.chunk_count} "
                f"visual_blocks={result.visual_block_count}"
            )
    print(
        f"total={summary.total} success={summary.success} "
        f"skipped={summary.skipped} failed={summary.failed}"
    )


if __name__ == "__main__":
    main()
