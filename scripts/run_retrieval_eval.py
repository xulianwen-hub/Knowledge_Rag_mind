"""只评估检索（不经过生成）的 v2 评估脚本。

对每条带 expected_evidence 的样本，分别计算：
- Dense 向量检索
- BM25 全文检索
- 混合检索（RRF）
- 混合检索 + Reranker

在每个阶段上计算文档召回、证据 chunk 召回、证据页召回（@5 / @10）。
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from knowresearch.bootstrap import (
    build_embedding,
    build_production_document_store,
    build_production_fulltext_store,
    build_production_vector_store,
    build_reranker,
)
from knowresearch.core.retrieval.reranker import Reranker
from knowresearch.core.retrieval.retriever import Retriever
from knowresearch.evaluation import load_eval_cases

ROOT = Path(__file__).resolve().parents[1]


def _chunk(record):
    from knowresearch.core.schemas import Chunk

    return Chunk(**record.model_dump())


def _norm(text: str) -> str:
    return "".join(text.split())


def _matches_chunk(chunk, evidence, titles) -> bool:
    if titles.get(chunk.document_id, "") != evidence.document_title:
        return False
    if evidence.chunk_id and chunk.id == evidence.chunk_id:
        return True
    if evidence.quote and _norm(evidence.quote) in _norm(chunk.content):
        return True
    return False


def _matches_page(chunk, evidence, titles) -> bool:
    return (
        titles.get(chunk.document_id, "") == evidence.document_title
        and bool(evidence.page)
        and chunk.page == evidence.page
    )


def _stage_metrics(case, chunks, titles, top_k):
    top = chunks[:top_k]
    retrieved_titles = list(
        dict.fromkeys(
            titles.get(chunk.document_id, "")
            for chunk in top
            if titles.get(chunk.document_id, "")
        )
    )
    expected_titles = case.expected_document_titles
    if expected_titles:
        doc_hits = sum(1 for title in expected_titles if title in retrieved_titles)
        doc_recall = doc_hits / len(expected_titles)
    else:
        doc_recall = 0.0

    mrr = 0.0
    for rank, title in enumerate(retrieved_titles, start=1):
        if title in expected_titles:
            mrr = 1.0 / rank
            break

    evidence = case.expected_evidence
    if evidence:
        chunk_hits = sum(
            1
            for item in evidence
            if any(_matches_chunk(chunk, item, titles) for chunk in top)
        )
        page_hits = sum(
            1
            for item in evidence
            if any(_matches_page(chunk, item, titles) for chunk in top)
        )
        chunk_recall = chunk_hits / len(evidence)
        page_recall = page_hits / len(evidence)
    else:
        chunk_recall = 0.0
        page_recall = 0.0

    return {
        "doc_recall": doc_recall,
        "chunk_recall": chunk_recall,
        "page_recall": page_recall,
        "doc_mrr": mrr,
    }


def _mean(values):
    return round(sum(values) / len(values), 4) if values else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="只运行检索评估（不生成答案）")
    parser.add_argument(
        "--eval-path",
        default="data/eval/qa_set_v2.jsonl",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-dir", default="data/eval/reports")
    args = parser.parse_args()

    cases = load_eval_cases(args.eval_path)
    if args.limit is not None:
        cases = cases[: args.limit]
    cases = [
        case
        for case in cases
        if case.should_answer and case.expected_evidence
    ]

    doc_store = build_production_document_store()
    titles = {doc.id: doc.file_name for doc in doc_store.list_documents()}
    vector_store = build_production_vector_store()
    fulltext_store = build_production_fulltext_store(vector_store)
    embedding = build_embedding()
    retriever = Retriever(vector_store, fulltext_store, embedding)
    reranker = Reranker(build_reranker())

    stage_names = ["dense", "bm25", "hybrid", "hybrid_rerank"]
    per_case = []
    latencies = {name: [] for name in stage_names}
    aggregate = {
        name: {
            k: {"doc_recall": [], "chunk_recall": [], "page_recall": [], "doc_mrr": []}
            for k in (5, 10)
        }
        for name in stage_names
    }

    for case in cases:
        query = case.question
        started = time.perf_counter()
        dense_chunks = [_chunk(record) for record, _ in vector_store.search(
            embedding.embed_query(query), top_k=10
        )]
        latencies["dense"].append((time.perf_counter() - started) * 1000)

        started = time.perf_counter()
        bm25_chunks = [_chunk(record) for record, _ in fulltext_store.search(query, top_k=10)]
        latencies["bm25"].append((time.perf_counter() - started) * 1000)

        started = time.perf_counter()
        hybrid_chunks = retriever.retrieve(query)
        latencies["hybrid"].append((time.perf_counter() - started) * 1000)

        started = time.perf_counter()
        rerank_chunks = reranker.rerank(query, hybrid_chunks, top_k=10)
        latencies["hybrid_rerank"].append((time.perf_counter() - started) * 1000)

        stages = {
            "dense": dense_chunks,
            "bm25": bm25_chunks,
            "hybrid": hybrid_chunks,
            "hybrid_rerank": rerank_chunks,
        }
        row = {"id": case.id, "question": case.question, "stages": {}}
        for name in stage_names:
            row["stages"][name] = {}
            for k in (5, 10):
                metrics = _stage_metrics(case, stages[name], titles, k)
                row["stages"][name][str(k)] = metrics
                for metric, value in metrics.items():
                    aggregate[name][k][metric].append(value)
        per_case.append(row)

    summary = {}
    for name in stage_names:
        summary[name] = {
            f"k{k}": {
                metric: _mean(values)
                for metric, values in aggregate[name][k].items()
            }
            for k in (5, 10)
        }
        summary[name]["avg_latency_ms"] = round(
            sum(latencies[name]) / len(latencies[name]), 2
        )

    report = {
        "eval_path": args.eval_path,
        "cases": len(cases),
        "metrics": summary,
        "per_case": per_case,
    }
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"retrieval_eval_{stamp}.json"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# 检索评估报告（不经过生成）",
        "",
        f"- 评估集：{args.eval_path}",
        f"- 样本数：{len(cases)}",
        "",
        "| 阶段 | 文档召回@5 | 证据 chunk 召回@5 | 证据页召回@5 | 文档召回@10 | 证据 chunk 召回@10 | 证据页召回@10 | 平均耗时 ms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name in stage_names:
        s = summary[name]
        lines.append(
            "| {name} | {d5} | {c5} | {p5} | {d10} | {c10} | {p10} | {lat} |".format(
                name=name,
                d5=s["k5"]["doc_recall"],
                c5=s["k5"]["chunk_recall"],
                p5=s["k5"]["page_recall"],
                d10=s["k10"]["doc_recall"],
                c10=s["k10"]["chunk_recall"],
                p10=s["k10"]["page_recall"],
                lat=s["avg_latency_ms"],
            )
        )
    md_path = output_dir / f"retrieval_eval_{stamp}.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"报告已保存: {json_path}")
    print(f"Markdown: {md_path}")


if __name__ == "__main__":
    main()
