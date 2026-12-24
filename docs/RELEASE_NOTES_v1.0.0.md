# KnowResearch v1.0.0 Release Notes

发布日期：2026-12-24  
分支：`rag-only`  
标签：`v1.0.0`

## 版本定位

KnowResearch v1.0 是面向科研论文的**纯 RAG 知识库问答系统**：PDF / Word 入库后，
通过 pgvector 语义检索 + BM25 全文检索 + RRF + BGE Reranker 取回证据，生成带文档、
页码与图表证据的流式回答。不包含 Agent、工具调用、技能系统、长期用户记忆或 MCP。

## 主要功能

- PDF / Word 解析、标题级切块、哈希去重与对象存储
- pgvector 语义检索 + BM25 全文检索 + RRF + BGE Reranker
- DeepSeek 生成、SSE 流式输出、页码级引用与无答案拒答
- 图 / 表 / 公式视觉锚点懒处理；命中后按需交给 VLM
- Redis 多轮会话、滑动窗口与超长历史摘要
- FastAPI API、Streamlit 页面（概览 / 知识库 / RAG 问答 / 运行指标）
- v1 30 题、v2 90 题与纯检索四阶段评估
- 真实服务 10 步端到端验收脚本
- 仓库内置合成示例 `data/samples/sample_paper.pdf`

## 验证结果

| 项目 | 结果 |
|---|---|
| 离线测试 | 118 passed, 5 skipped |
| 真实依赖测试（PostgreSQL + Redis） | 123 passed |
| v1 端到端（30 题） | hit 1.0 / citation 0.98 / no-answer 1.0 / failure 0 |
| v2 端到端（90 题） | hit 1.0 / chunk 0.8676 / page 0.9191 / citation 0.9637 / no-answer 0.9545 / failure 0 |
| v2 纯检索（68 题） | hybrid_rerank chunk@5 0.8676 / page@5 0.9118 |
| 延迟（v2） | 文本题 P95 10.64s / 视觉题 P95 64.58s / 全量 P95 20.95s（仅记录） |
| 真实服务验收 | `ACCEPTANCE OK (10/10)` |
| 人工抽检 | 20 条：17 通过、2 部分通过、1 未通过 |

## 快速开始

```powershell
python scripts\setup_env.py
.\.venv\Scripts\Activate.ps1
python scripts\up.py
python scripts\seed.py --limit 3
python scripts\acceptance.py
```

页面：http://127.0.0.1:8501  
API 文档：http://127.0.0.1:8000/docs

## 已知限制

- 视觉抽取基于 PyMuPDF 启发式，不含 OCR / Docling / MinerU 与精确 bbox 裁图。
- 无文档删除 / 覆盖 / 重建索引；当前只支持上传、列表与哈希去重（计划 v1.1）。
- 无认证、多租户、限流、审计；定位为本地展示与评估项目。
- v2 对比题证据 chunk 召回 0.2、证据页召回 0.55，是主要质量短板。
- 视觉题走 VLM，延迟显著高于文本题；延迟按文本 / 视觉拆分记录。
- 无答案识别依赖固定前缀，语义拒答可能漏计。
- 评估语料不随仓库分发，复现指标需要同一批论文。

## 文档

- [完成定义](DEFINITION_OF_DONE.md)
- [评估说明](EVALUATION.md)
- [人工抽检](SPOT_CHECK.md)
- [验收记录](ACCEPTANCE.md)
- [开发计划](DEVELOPMENT_PLAN.md)
