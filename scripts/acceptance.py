"""真实服务端到端验收。

前置条件：
- PostgreSQL / Redis 已启动；
- FastAPI（默认 http://127.0.0.1:8000）和 Streamlit（默认 8501）已启动；
- 知识库已导入至少 3 篇文档（首次可运行 python scripts/seed.py --limit 3）。

用法：
    python scripts/acceptance.py
    python scripts/acceptance.py --pdf data/samples/sample_paper.pdf

脚本会：
1. 检查 /health/ready；
2. 检查知识库已有文档；
3. 上传内置示例；
4. 再次上传同一文件并确认 skipped；
5. 文本问答并检查引用；
6. 视觉问题并检查视觉引用 / 视觉资产；
7. 无答案问题确认拒答；
8. 多轮追问；
9. 检查 trace；
10. 检查 Streamlit 健康状态。
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

import httpx


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PDF = PROJECT_ROOT / "data" / "samples" / "sample_paper.pdf"
VISUAL_TYPES = {"figure", "table", "formula"}
NO_ANSWER_PREFIX = "未找到相关内容"


class AcceptanceError(RuntimeError):
    pass


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AcceptanceError(message)


def _iter_sse(response: httpx.Response):
    for line in response.iter_lines():
        if line.startswith("data: "):
            yield json.loads(line[6:])


def _chat(client: httpx.Client, question: str, session_id: str) -> dict:
    response = client.post(
        "/chat",
        json={"question": question, "session_id": session_id},
    )
    response.raise_for_status()
    return response.json()


def _upload(client: httpx.Client, pdf_path: Path) -> dict:
    response = client.post(
        "/documents/upload",
        files={"file": (pdf_path.name, pdf_path.read_bytes(), "application/pdf")},
    )
    response.raise_for_status()
    return response.json()


def _trace(client: httpx.Client, trace_id: str) -> dict:
    response = client.get(f"/traces/{trace_id}")
    response.raise_for_status()
    return response.json()


def main() -> None:
    parser = argparse.ArgumentParser(description="KnowResearch 真实服务端到端验收")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--frontend-url", default="http://127.0.0.1:8501")
    parser.add_argument("--pdf", default=str(DEFAULT_PDF))
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()

    pdf_path = Path(args.pdf).resolve()
    _check(pdf_path.is_file(), f"找不到示例文档: {pdf_path}")
    base_url = args.base_url.rstrip("/")
    frontend_url = args.frontend_url.rstrip("/")

    with httpx.Client(base_url=base_url, timeout=args.timeout) as client:
        # 1. readiness
        ready = client.get("/health/ready")
        ready.raise_for_status()
        ready_data = ready.json()
        _check(
            ready_data.get("status") == "ok",
            f"服务未就绪: {ready_data}",
        )
        print("[1/10] /health/ready ok")

        # 2. knowledge base has documents
        docs = client.get("/documents").json().get("documents", [])
        _check(
            len(docs) >= 3,
            "知识库文档少于 3 篇，请先运行 python scripts/seed.py --limit 3",
        )
        print(f"[2/10] 知识库已有 {len(docs)} 篇文档")

        # 3. upload the sample (new document) and check chunks
        first = _upload(client, pdf_path)
        _check(not first.get("error"), f"上传失败: {first.get('error')}")
        if first.get("skipped"):
            print("[3/10] 示例已在知识库中，跳过新增上传检查")
        else:
            _check(
                int(first.get("chunk_count", 0)) > 0,
                f"上传后 chunk_count 为 0: {first}",
            )
            print(
                f"[3/10] 上传成功 chunks={first.get('chunk_count')} "
                f"visual_blocks={first.get('visual_block_count')}"
            )

        # 4. duplicate upload should be skipped
        second = _upload(client, pdf_path)
        _check(
            bool(second.get("skipped")) is True,
            f"重复上传未返回 skipped: {second}",
        )
        print("[4/10] 重复上传返回 skipped")
        docs = client.get("/documents").json().get("documents", [])
        _check(
            any(item.get("file_name") == pdf_path.name for item in docs),
            "文档列表中没有刚上传的示例",
        )

        # 5. text chat with citations
        session_id = uuid.uuid4().hex
        chat = _chat(
            client,
            "What is the main contribution of the sample paper?",
            session_id,
        )
        _check(bool(chat.get("text")), "文本问答没有回答")
        citations = chat.get("citations") or []
        _check(bool(citations), "文本问答没有引用")
        _check(
            any(item.get("document_title") == pdf_path.name for item in citations),
            "文本问答引用未指向示例文档",
        )
        _check(
            any(
                item.get("page", 0) > 0
                for item in citations
                if item.get("document_title") == pdf_path.name
            ),
            "文本问答引用缺少页码",
        )
        print(
            f"[5/10] 文本问答 ok citations={len(citations)} "
            f"trace={chat.get('trace_id')}"
        )

        # 6. visual question + visual asset
        visual = _chat(
            client,
            "What does Fig. 1 show in the sample paper? Please cite it.",
            uuid.uuid4().hex,
        )
        visual_citations = visual.get("citations") or []
        visual_items = [
            item
            for item in visual_citations
            if item.get("block_type") in VISUAL_TYPES
        ]
        _check(bool(visual_items), "视觉问答没有返回视觉引用")

        trace = _trace(client, visual.get("trace_id", ""))
        metadata = trace.get("metadata") or {}
        top_chunks = metadata.get("top_chunks") or []
        visual_top = next(
            (
                item
                for item in top_chunks
                if item.get("block_type") in VISUAL_TYPES
                and item.get("chunk_id")
            ),
            None,
        )
        _check(visual_top is not None, "trace 中没有视觉证据 chunk")
        visual_chunk_id = visual_top["chunk_id"]
        asset = client.get(f"/visual-assets/{visual_chunk_id}")
        _check(
            asset.status_code == 200
            and asset.headers.get("content-type", "").startswith("image/"),
            f"视觉资产读取失败: status={asset.status_code}",
        )
        print(
            f"[6/10] 视觉证据 ok type={visual_top.get('block_type')} "
            f"label={visual_top.get('label')} page={visual_top.get('page')}"
        )

        # 7. unanswerable question should refuse
        no_answer = _chat(
            client,
            "What is the exact boiling point of mercury according to the sample paper?",
            uuid.uuid4().hex,
        )
        _check(
            (no_answer.get("text") or "").startswith(NO_ANSWER_PREFIX),
            f"无答案问题未拒答: {(no_answer.get('text') or '')[:120]}",
        )
        print("[7/10] 无答案问题正确拒答")

        # 8. multi-turn
        multi_session = uuid.uuid4().hex
        first_turn = _chat(
            client,
            "What is the main contribution of the sample paper?",
            multi_session,
        )
        second_turn = _chat(
            client,
            "Please summarize that contribution in one sentence.",
            multi_session,
        )
        _check(bool(first_turn.get("text")), "多轮第一轮没有回答")
        _check(bool(second_turn.get("text")), "多轮第二轮没有回答")
        _check(bool(second_turn.get("citations")), "多轮第二轮没有引用")
        print("[8/10] 多轮追问 ok")

        # 9. trace
        chat_trace = _trace(client, chat.get("trace_id", ""))
        chat_metadata = chat_trace.get("metadata") or {}
        _check(
            bool(chat_metadata.get("stage_timings")),
            "trace 缺少阶段耗时",
        )
        _check(
            bool(chat_metadata.get("top_chunks")),
            "trace 缺少证据 chunks",
        )
        print(
            f"[9/10] trace ok timings={chat_metadata.get('stage_timings')} "
            f"top_chunks={len(chat_metadata.get('top_chunks') or [])}"
        )

    # 10. Streamlit health
    frontend = httpx.get(f"{frontend_url}/_stcore/health", timeout=30.0)
    _check(
        frontend.status_code == 200 and frontend.text.strip() == "ok",
        f"Streamlit 未就绪: status={frontend.status_code} body={frontend.text[:80]}",
    )
    print(f"[10/10] Streamlit health ok ({frontend_url})")
    print("ACCEPTANCE OK (10/10)")


if __name__ == "__main__":
    main()
