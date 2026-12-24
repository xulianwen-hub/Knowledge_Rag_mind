# 知研 KnowResearch

面向科研论文场景的纯 RAG 知识库问答系统。

```text
PDF / Word
  → 结构解析与标题级切块
  → 图/表/公式视觉锚点（入库只保存裁图与锚点，不做 VLM 理解）
  → PostgreSQL + pgvector
  → pgvector 语义召回 + BM25 全文召回
  → RRF 融合
  → BGE Reranker
  → 上下文预算控制
  → 文本 / 图文证据交给 DeepSeek 或 VLM
  → 带页码与视觉证据的流式回答
```

项目聚焦检索增强生成，不包含 Agent、技能系统、长期用户画像、工具调用或 MCP。

## 功能

- PDF / Word 文档解析、标题级切块、哈希去重和对象存储
- pgvector 语义检索与 BM25 全文检索
- RRF 融合、BGE Reranker 重排和上下文预算控制
- DeepSeek 生成、SSE 流式输出和页码级引用
- 图/表/公式懒处理：入库保存页面裁图与文本锚点，检索命中后按需交给 VLM
- Redis 多轮会话、滑动窗口和超长历史摘要
- trace、阶段耗时、请求指标与 30 条 RAG 评估集
- 90 条带 chunk/页码真值的 v2 评估集与检索基线脚本
- FastAPI API 与 Streamlit 项目展示页面

## 页面展示

### 项目概览

![RAG 项目概览](docs/assets/01-rag-overview.png)

### 知识库

![RAG 知识库](docs/assets/03-rag-knowledge.png)

### 运行指标

![RAG 运行指标](docs/assets/04-rag-metrics.png)

## 环境准备

要求 Python 3.11+、Docker Desktop。项目使用本地 BGE 模型，并支持直接读取
Hugging Face cache 内的完整 snapshot。

```powershell
python scripts/setup_env.py
.\.venv\Scripts\Activate.ps1
```

复制 `.env.example` 并填写 `DEEPSEEK_API_KEY`（如果尚未创建 `.env`）。视觉问答还需要配置
`VLM_API_KEY`、`VLM_BASE_URL`、`VLM_MODEL`（OpenAI 兼容的多模态 endpoint）。

不依赖 Docker 和外部 API 的离线验证默认使用仓库内置的合成示例
`data/samples/sample_paper.pdf`：

```powershell
python scripts\smoke.py
# 也可以用真实论文验证
python scripts\smoke.py --path data\raw\某篇论文.pdf
```

## 启动

```powershell
python scripts\up.py
```

访问：

- 页面：http://127.0.0.1:8501
- API 文档：http://127.0.0.1:8000/docs
- 就绪检查：http://127.0.0.1:8000/health/ready

导入少量真实论文：

```powershell
python scripts\seed.py --limit 3
```

停止服务：

```powershell
python scripts\down.py
```

### 视觉证据（懒处理）

- 入库时从 PDF 中启发式抽取图/表标题和公式行，保存页面 PNG 与文本 anchor chunk；
  **不对图表/公式做 VLM 描述或格式转换**。
- 检索命中视觉 anchor，或正文引用了相关图/表/公式编号时，把文字证据与页面裁图一起交给 VLM
  生成回答；`/chat` 返回的引用包含 `block_type`、`label`、`page`、`asset_key`。
- 图片通过 `GET /visual-assets/{chunk_id}` 读取，Streamlit 会在引用下方展示图片。
- 如果 VLM 未配置，视觉问题会回退到文本证据路径。
- 视觉问答会把命中的页面图片发送到配置的 VLM endpoint，请按数据合规要求配置。
- 已入库但没有视觉锚点的历史文档，可以补建（不重切、不重嵌正文）：

```powershell
python scripts\backfill_visuals.py
```

当前视觉抽取是基于 PyMuPDF 的启发式实现，暂未接入 Docling/MinerU 等版面解析器；
扫描件 OCR 和精确的 bbox 裁图仍属于后续增强范围。

## 测试与评估

```powershell
python -m pytest
python scripts\run_eval.py --limit 10
```

v2 评估使用同一批论文，论文本身不入库；语料清单见
`data/eval/corpus_manifest.json`，全量导入使用：

```powershell
python scripts\seed.py --all
```

启动 PostgreSQL 和 Redis 后，可同时运行真实集成测试：

```powershell
$env:RUN_P1_INTEGRATION="1"
python -m pytest
```

测试覆盖文档解析、视觉锚点抽取与入库、检索、重排、引用、图文/流式问答、
模型路径、向量维度、前端页面，以及 PostgreSQL / Redis 集成测试。

如果已有旧版本数据库，并且启动时提示向量表维度不一致，请备份后重建纯 RAG
数据库，不要删除 `data/raw`、`data/processed` 或模型目录。

## 架构

```mermaid
flowchart LR
    UI[Streamlit] --> API[FastAPI]
    API --> QA[QAEngine]
    QA --> RET[Retriever]
    RET --> VEC[(pgvector)]
    RET --> BM25[BM25]
    RET --> RRF[RRF]
    RRF --> RR[BGE Reranker]
    RR --> CFG[引用与上下文]
    CFG --> LLM[DeepSeek]
    CFG --> VLM[VLM 图文回答]
    VLM --> LLM
```

核心目录：

```text
src/knowresearch/
├── ingestion/       # 文档解析与切块
├── core/            # 检索、重排、引用、生成与 QAEngine
├── adapters/        # PostgreSQL、Redis、PDF/Word 与模型适配器
├── evaluation/      # 检索与引用评估
└── api/             # FastAPI
frontend/            # Streamlit 展示页
scripts/             # 环境、启动、导入、验证与评估脚本
```

## 数据隔离

- 原始论文：`data/raw/`
- 解析资料：`data/processed/`
- 模型权重：`models/`
- 运行文件：`data/files/`

论文、模型权重、运行数据与 `.env` 均被 Git 忽略。
