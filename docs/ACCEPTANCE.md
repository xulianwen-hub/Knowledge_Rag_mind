# 真实服务端到端验收记录（v1.0）

- 日期：2026-12-24
- 分支：`rag-only`
- 环境：Windows、Docker Desktop、PostgreSQL 16 / pgvector、Redis 7
- 服务：FastAPI `http://127.0.0.1:8000`、Streamlit `http://127.0.0.1:8501`
- 模型：本地 BGE Embedding / Reranker、DeepSeek、Qwen VLM
- 入口文档：`data/samples/sample_paper.pdf`（2 页合成示例）

## 执行命令

```powershell
python scripts\up.py
python scripts\acceptance.py
```

验收前知识库已有 61 篇文档（2026-12-24 的 v2 评估语料）。

## 10 步结果

| 步骤 | 检查 | 结果 |
|---|---|---|
| 1 | `/health/ready` | `ok` |
| 2 | 知识库文档 | 61 篇 |
| 3 | 上传内置示例 | `chunks=12`、`visual_blocks=3` |
| 4 | 重复上传 | 返回 `skipped` |
| 5 | 文本问答 | 有回答、4 条引用，引用指向示例并带页码 |
| 6 | 视觉问题 | 视觉引用 `type=figure`、`label=Fig. 1`、`page=1`，`/visual-assets/{chunk_id}` 返回 PNG |
| 7 | 无答案问题 | 回答以“未找到相关内容”开头 |
| 8 | 多轮追问 | 两轮均有回答与引用 |
| 9 | trace | 可读取阶段耗时与 5 个证据 chunk |
| 10 | Streamlit | `/_stcore/health` 为 `ok` |

最终输出：`ACCEPTANCE OK (10/10)`。

trace 阶段耗时（文本问答）：`retrieve_ms 1660.37`、`rerank_ms 9517.16`、
`generate_ms 11624.3`，`top_chunks=5`。

## 验收后的本地状态

- 示例已写入本地知识库：`document_id=becc711b4fcb4111b646aae03fc07327`、
  2 页、3 个视觉块、2 个视觉页图。
- 知识库文档数从 61 变为 62。
- 重复运行 `scripts/acceptance.py` 时，步骤 3 会提示示例已存在并跳过新增上传检查；
  其余步骤继续验证去重、问答、视觉、拒答、多轮与 trace。

## 重启后复验

- 执行 `python scripts\down.py` 后重新 `python scripts\up.py`，再次运行
  `python scripts\acceptance.py`，结果仍为 `ACCEPTANCE OK (10/10)`。
- 此时知识库为 62 篇，示例已存在，步骤 3 按脚本逻辑跳过新增上传检查；
  其余步骤（去重、问答、视觉、拒答、多轮、trace、Streamlit）全部通过。
- API `/openapi.json` 的 `info.version` 与包版本均为 `1.0.0`。

## 页面检查

- 已运行 `python scripts\capture_screenshots.py`，通过 Edge 打开并截取：
  项目概览、知识库、RAG 问答、运行指标、API 文档。
- 截图保存在 `docs/assets/`，覆盖当前 UI（知识库列表包含内置示例）。
- 前端离线测试（`tests/test_frontend_rag.py`）同时通过。
