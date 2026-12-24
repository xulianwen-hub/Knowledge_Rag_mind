"""KnowResearch 纯 RAG 展示页面。"""

from __future__ import annotations

import os
import uuid

import streamlit as st

from frontend.api_client import ApiError, KnowResearchApiClient


st.set_page_config(
    page_title="KnowResearch · RAG 科研知识库",
    page_icon="📚",
    layout="wide",
)

PAGES = ["项目概览", "知识库", "RAG 问答", "运行指标"]
_PAGE_BY_QUERY = {
    "overview": "项目概览",
    "knowledge": "知识库",
    "chat": "RAG 问答",
    "metrics": "运行指标",
}

st.markdown(
    """
    <style>
    .rag-hero {padding: 1.5rem 1.8rem; border-radius: 18px;
      background: linear-gradient(120deg,#102a43,#1f6f8b);
      color: white; margin-bottom: 1.2rem;}
    .rag-hero h1 {margin: 0 0 .4rem 0; font-size: 2rem;}
    .rag-hero p {margin: 0; opacity: .88;}
    .pipeline-card {padding: 1rem; border: 1px solid #d9e2ec;
      border-radius: 14px; background: white; min-height: 118px;}
    .pipeline-card small {color: #627d98;}
    </style>
    """,
    unsafe_allow_html=True,
)


def _client() -> KnowResearchApiClient:
    base_url = st.session_state.get(
        "api_base_url",
        os.getenv("KNOWRESEARCH_API_URL", "http://localhost:8000"),
    )
    return KnowResearchApiClient(base_url=base_url, timeout_seconds=180)


def _init_state() -> None:
    st.session_state.setdefault("session_id", uuid.uuid4().hex)
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault(
        "api_base_url",
        os.getenv("KNOWRESEARCH_API_URL", "http://localhost:8000"),
    )


def _render_sidebar() -> str:
    st.sidebar.title("KnowResearch")
    st.sidebar.caption("科研文档 RAG 知识库")
    st.session_state["api_base_url"] = st.sidebar.text_input(
        "API 地址", value=st.session_state["api_base_url"]
    )
    try:
        readiness = _client().readiness()
        if readiness.get("status") == "ok":
            st.sidebar.success("RAG 服务已就绪")
        else:
            st.sidebar.warning("部分依赖未就绪")
    except ApiError as exc:
        st.sidebar.error(f"API 不可用：{exc}")
    selected = _PAGE_BY_QUERY.get(st.query_params.get("page", "overview"), "项目概览")
    return st.sidebar.radio("功能", PAGES, index=PAGES.index(selected))


def _render_overview() -> None:
    st.markdown(
        """
        <div class="rag-hero">
          <h1>KnowResearch · 科研文档 RAG</h1>
          <p>文档解析 → 混合召回 → RRF → Reranker → 引用生成</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    steps = [
        ("01 · 文档摄取", "PDF / Word 解析、标题级切块、哈希去重"),
        ("02 · 混合召回", "pgvector 语义检索 + BM25 全文检索"),
        ("03 · 证据重排", "RRF 融合、BGE Reranker、上下文预算"),
        ("04 · 可信回答", "SSE 流式输出、文档与页码级引用"),
    ]
    columns = st.columns(4)
    for column, (title, description) in zip(columns, steps):
        with column:
            st.markdown(
                f'<div class="pipeline-card"><b>{title}</b><br><br>'
                f"<small>{description}</small></div>",
                unsafe_allow_html=True,
            )
    st.write("")
    try:
        client = _client()
        documents = client.list_documents().get("documents", [])
        metrics = client.metrics()
        counters = metrics.get("counters", {})
        col1, col2, col3 = st.columns(3)
        col1.metric("已入库文档", len(documents))
        col2.metric("累计问答", int(counters.get("qa_requests_total", 0)))
        col3.metric("成功回答", int(counters.get("qa_status_success_total", 0)))
    except ApiError as exc:
        st.info(f"启动后显示实时统计：{exc}")


def _render_knowledge() -> None:
    st.header("知识库")
    uploaded = st.file_uploader("上传 PDF / Word", type=["pdf", "docx"])
    if uploaded is not None and st.button("解析并入库", type="primary"):
        with st.spinner("正在解析、切块、向量化并建立全文索引……"):
            try:
                result = _client().upload_document(
                    uploaded.name, uploaded.getvalue()
                )
                if result.get("error"):
                    st.error(result["error"])
                elif result.get("skipped"):
                    st.info("文档已存在，哈希去重后跳过。")
                else:
                    st.success(
                        f"入库完成：{result.get('section_count', 0)} 个章节，"
                        f"{result.get('chunk_count', 0)} 个 chunk"
                    )
            except ApiError as exc:
                st.error(f"上传失败：{exc}")

    st.subheader("已入库文档")
    try:
        documents = _client().list_documents().get("documents", [])
        if documents:
            st.dataframe(
                [
                    {
                        "文件名": item.get("file_name", ""),
                        "类型": item.get("file_type", ""),
                        "页数": item.get("total_pages", 0),
                        "视觉块": item.get("visual_block_count", 0),
                        "文档 ID": item.get("id", ""),
                    }
                    for item in documents
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("知识库为空，请先上传一份 PDF 或 Word 文档。")
    except ApiError as exc:
        st.error(f"加载文档失败：{exc}")


def _render_citations(citations: list[dict]) -> None:
    seen_visual_assets: set[str] = set()
    for citation in citations:
        page = citation.get("page", 0)
        location = citation.get("document_title", "")
        if page:
            location += f" · 第 {page} 页"
        block_type = citation.get("block_type", "")
        label = citation.get("label", "")
        if block_type in {"figure", "table", "formula"}:
            kind_label = label or {
                "figure": "图",
                "table": "表",
                "formula": "公式",
            }.get(block_type, "视觉证据")
            st.caption(
                f"[{citation.get('index', '')}] {location} · {kind_label}"
            )
            if citation.get("chunk_id"):
                dedupe_key = citation.get("asset_key") or citation["chunk_id"]
                if dedupe_key not in seen_visual_assets:
                    seen_visual_assets.add(dedupe_key)
                    image_url = (
                        f"{_client().base_url}/visual-assets/"
                        f"{citation['chunk_id']}"
                    )
                    st.image(
                        image_url,
                        caption=f"{kind_label} · 第 {page} 页",
                        width=520,
                    )
        else:
            st.caption(
                f"[{citation.get('index', '')}] {location} · "
                f"{citation.get('section_title', '正文')}"
            )


def _render_trace(trace_id: str) -> None:
    if not trace_id:
        return
    try:
        trace = _client().get_trace(trace_id)
    except ApiError:
        return
    metadata = trace.get("metadata", {})
    with st.expander("本次检索证据与阶段耗时"):
        timings = metadata.get("stage_timings", {})
        columns = st.columns(max(1, len(timings)))
        for column, (name, value) in zip(columns, timings.items()):
            label = name.replace("_ms", "").replace("_", " ").title()
            column.metric(label, f"{value:.1f} ms")
        st.caption(
            f"召回 {metadata.get('candidate_count', 0)} 个候选，"
            f"重排后保留 {metadata.get('top_chunk_count', 0)} 个证据片段"
        )
        for index, chunk in enumerate(metadata.get("top_chunks", []), start=1):
            st.markdown(
                f"**证据 {index} · 第 {chunk.get('page', 0)} 页**"
            )
            st.write(chunk.get("content", "")[:700])


def _render_chat() -> None:
    st.header("RAG 问答")
    st.caption("回答只基于已入库文档，并展示引用与检索证据。")
    if st.button("新建会话"):
        st.session_state["messages"] = []
        st.session_state["session_id"] = uuid.uuid4().hex
        st.rerun()

    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            _render_citations(message.get("citations", []))
            _render_trace(message.get("trace_id", ""))

    question = st.chat_input("输入问题，例如：固定总容积下如何进行艇型优化？")
    if not question:
        return
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_text = ""
        citations: list[dict] = []
        trace_id = ""
        try:
            for event in _client().chat_stream(
                question, session_id=st.session_state["session_id"]
            ):
                event_type = event.get("type")
                if event_type == "meta":
                    trace_id = event.get("trace_id", "")
                elif event_type == "status":
                    placeholder.info(event.get("text", ""))
                elif event_type == "delta":
                    full_text += event.get("text", "")
                    placeholder.markdown(full_text)
                elif event_type == "done":
                    full_text = event.get("text", full_text)
                    citations = event.get("citations", [])
                    placeholder.markdown(full_text)
                    _render_citations(citations)
                    _render_trace(trace_id)
                elif event_type == "error":
                    st.error(event.get("detail", "问答失败"))
        except ApiError as exc:
            st.error(f"问答失败：{exc}")
    st.session_state["messages"].append(
        {
            "role": "assistant",
            "content": full_text,
            "citations": citations,
            "trace_id": trace_id,
        }
    )


def _render_metrics() -> None:
    st.header("运行指标")
    try:
        snapshot = _client().metrics()
    except ApiError as exc:
        st.error(f"加载指标失败：{exc}")
        return
    counters = snapshot.get("counters", {})
    histograms = snapshot.get("histograms", {})
    columns = st.columns(3)
    columns[0].metric("请求数", int(counters.get("qa_requests_total", 0)))
    latency = histograms.get("qa_latency_ms", {})
    columns[1].metric("平均延迟", f"{latency.get('avg', 0)} ms")
    columns[2].metric("最大延迟", f"{latency.get('max', 0)} ms")
    st.subheader("阶段耗时")
    stage_rows = [
        {"阶段": name, **values}
        for name, values in histograms.items()
        if name.startswith("qa_") and name != "qa_latency_ms"
    ]
    if stage_rows:
        st.dataframe(stage_rows, use_container_width=True, hide_index=True)
    st.subheader("原始指标")
    st.json(snapshot)


def main() -> None:
    _init_state()
    page = _render_sidebar()
    if page == "项目概览":
        _render_overview()
    elif page == "知识库":
        _render_knowledge()
    elif page == "RAG 问答":
        _render_chat()
    else:
        _render_metrics()


main()
