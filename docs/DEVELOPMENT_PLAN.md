# KnowResearch v1.0 开发计划（作品集版）

> 状态：**已批准；M1、M2、M3 本地完成（2026-12-24）；远端推送与 CI 受网络限制待办。**
> 配套完成标准：[DEFINITION_OF_DONE.md](DEFINITION_OF_DONE.md)

## 0. 计划原则

1. **范围冻结**：v1.0 不加新功能；文档删除 / 重建索引明确留到 v1.1。
2. **先可复现，再质量达标，最后发布**：顺序是 M1 → M2 → M3，不跳阶段。
3. **门槛不降**：不得通过修改评估集题目、真值或悄悄降低门槛来“达成”指标。
   如确需调整，必须写明原因并同步修改并重新评审 `DEFINITION_OF_DONE.md`。
4. **每一项都有退出条件**：每个里程碑结束时给出可复现的命令、报告或记录。
5. **只做通用修复**：针对评估失败项做通用改进，不对单题写特判。

## 1. 计划总览

| 里程碑 | 目标 | 主要工作 | 退出条件 | 预计 |
|---|---|---|---|---|
| **M1 工程可复现** | 干净环境能跑、CI 全绿、当前重构安全落盘 | 提交基线、修复无 Key 启动、离线冒烟自包含、清理残留 | 无 `.env` 无 Key 时离线测试 + 冒烟全过；CI 绿 | 0.5–1 天 |
| **M2 质量达标** | 真实依赖全绿，v2 端到端达标，v1 不回归 | Docker 集成测试、固定评估语料流程、跑 v2 90 题、按需修复、汇总报告 | 集成测试全部通过（当前 123 条）；v2 / v1 / 检索报告达到门槛 | 1–1.5 天 |
| **M3 发布收口** | 真实服务可演示，文档一致，正式发版 | 端到端验收脚本、真实服务验收、README/截图/版本、合并与 tag | DoD 清单全部勾选；`v1.0.0` tag 已创建 | 0.5–1 天 |

预计总投入：**2.5–3.5 个工作日**（取决于是否要修 v2 暴露的检索 / 拒答问题）。

---

## 2. M1：工程可复现（0.5–1 天）

**目标：** 任何机器、干净 clone、没有 `.env` 和 API Key 时，离线测试与离线冒烟都能通过；
当前 `rag-only` 重构先有一个安全提交点；CI 变绿。

### T1.1 提交当前重构为基线

- 在 `rag-only` 分支提交当前未提交的纯 RAG 重构（不动业务代码）。
- 产出：一个可回退的 commit。
- 退出条件：`git status` 干净（仅忽略目录可有文件），本地测试结果不下降。

### T1.2 修复“无 Key 时导入即失败”

- 涉及：`src/knowresearch/config/settings.py`、`src/knowresearch/bootstrap.py`。
- 具体：
  - `LLMConfig.api_key` 缺省允许为空，不在模块导入阶段抛错；
  - 仅在非 demo 模式真正构建 LLM 时校验 Key，并给出明确错误；
  - 补充测试：无 Key 可导入、demo 可运行、生产构建报错清晰。
- 退出条件：清空 `DEEPSEEK_API_KEY` 后 `import knowresearch.config` 成功；非 demo 构建 LLM 时才报错。

### T1.3 让离线冒烟自包含

- 现状问题：`scripts/smoke.py` 依赖 `data/processed/` 下的论文，而论文不入库；
  干净 clone 没有论文，冒烟会直接退出。
- 具体：
  - 在 `tests/fixtures/` 放一份小型示例 PDF（或由脚本生成），内容覆盖正文 chunk
    与图 / 表标题，便于验证视觉锚点；
  - `scripts/smoke.py` 默认使用内置示例，支持 `--path` 指定真实论文；
  - 保留“临时数据库 + 临时对象存储 + 不依赖外部 API”的方式。
- 退出条件：干净 clone 下 `python scripts/smoke.py` 成功，且不需要 `data/processed/`。

### T1.4 CI 与代码清理

- 更新 `.github/workflows/tests.yml`：加入离线冒烟步骤，确保无 Secret 也能运行。
- 清理失效内容：
  - `core/ports/traces.py` 中仍提到旧技能系统的 docstring；
  - 已不再使用的旧空包 / 目录；
  - 与当前纯 RAG 定位不符的说明。
- 退出条件：GitHub Actions 绿；本地离线测试与冒烟绿；无失效引用。

### M1 阶段验收

```powershell
python -m pip install -e ".[dev]"
python -m pytest
python scripts\smoke.py
```

在**无 `.env`、无 API Key** 的环境下上述命令全部通过；CI 为绿。

---

## 3. M2：质量达标（1–1.5 天）

**目标：** 真实 PostgreSQL / Redis 下集成测试全绿；用完整语料跑出 v2 90 题端到端报告；
达到 DoD 指标；v1 不回归；评估流程可重复。

### T2.1 启动真实依赖并跑集成测试

- 启动 Docker Desktop，`docker compose up -d postgres redis`。
- 运行 `RUN_P1_INTEGRATION=1 python -m pytest`。
- 若失败，按存储 / 连接 / 迁移问题修复，不跳过。
- 退出条件：**全部测试通过（当前 123 条，含 5 条真实依赖集成），0 failed，0 skipped**。

### T2.2 固定评估语料与导入流程

- 把当前评估语料清单（文件名 + sha256 + 数量）纳入版本库，例如
  `data/eval/corpus_manifest.json`；
- 为全量导入提供明确命令（给 `seed.py` 增加 `--all`，或在 README 写清 `--limit` 用法）；
- README 写明：论文本身因体积 / 版权不入库，复现指标需要同一批语料；
- 用当前语料重建 / 校验索引，保证 chunk 与评估集可匹配。
- 退出条件：按文档命令能从空库导完语料；`run_retrieval_eval.py` 能复现基线量级。

### T2.3 跑 v2 90 题端到端

- 运行：
  ```powershell
  python scripts\run_eval.py --eval-path data\eval\qa_set_v2.jsonl
  ```
- 产出：完整 JSON / Markdown 报告；逐题失败清单；按题型（事实 / 方法 / 综述 /
  对比 / 无答案）统计。
- 退出条件：报告已生成，指标逐项对照 DoD 门槛。

### T2.4 按需修复未达标项

只做通用修复，按问题来源区分：

- **检索侧**：top_k、RRF、重排、上下文预算、视觉锚点扩展；
- **生成侧**：证据不足时的拒答策略、引用提取；
- **对比 / 综述题**：多文档证据拼装是否完整；
- **无答案题**：17 道域内近似无答案 + 5 道域外题，单独分析。

每轮修改后至少重跑受影响的评估，最终同时满足 v1 与 v2 门槛。
退出条件：DoD 第 3 节全部门槛通过；若某门槛无法达到，先停下来说明原因，
不静默降低标准。

### T2.5 回归与记录

- 重跑 v1 30 题与 v2 纯检索四阶段；
- 新增 `docs/EVALUATION.md`：评估方法、命令、门槛、实测结果、无答案分类结果、
  已知限制；
- 因为原始报告被 Git 忽略，把关键结果摘要写入受版本控制的文档。
- 退出条件：三份报告（v1、v2 端到端、v2 纯检索）与文档记录一致。

### M2 阶段验收

```powershell
$env:RUN_P1_INTEGRATION="1"; python -m pytest
python scripts\run_retrieval_eval.py
python scripts\run_eval.py --eval-path data\eval\qa_set_v2.jsonl
python scripts\run_eval.py
```

全部通过且报告指标达到 `DEFINITION_OF_DONE.md` 第 3 节。

---

## 4. M3：发布收口（0.5–1 天）

**目标：** 真实服务从空库到问答的 10 步验收可复现；文档与代码一致；正式发布 v1.0.0。

### T3.1 端到端验收脚本

- 新增 `scripts/acceptance.py`（HTTP 调用真实 API），覆盖：
  1. `/health/ready` 就绪；
  2. 上传示例文档成功；
  3. 重复上传返回 `skipped`；
  4. `/documents` 列表可见；
  5. `/chat` 返回引用；
  6. `/chat/stream` 流式返回；
  7. 视觉资产可读取（示例含图表锚点时）；
  8. 无答案问题正确拒答；
  9. 多轮追问可用；
  10. `/traces/{trace_id}` 可取回证据与耗时。
- 支持 `--base-url` 与 `--pdf`；可选用真实论文。
- 退出条件：对 `scripts/up.py` 启动的服务运行一次即通过，输出可复制的验收记录。

### T3.2 真实服务与页面验收

- 执行 `python scripts\up.py`、`python scripts\status.py`；
- 手工 / 脚本逐页检查：项目概览、知识库、RAG 问答、运行指标；
- UI 有变化时运行 `scripts\capture_screenshots.py` 重拍截图；无变化则保留。
- 退出条件：四个页面可用；截图与当前 UI 一致。

### T3.3 文档与版本

- README 补齐：
  - 实测指标表（v1 / v2 / 检索）；
  - 离线测试与真实依赖测试的区别；
  - 评估语料说明与限制；
  - 已知限制：启发式视觉抽取、无删除接口、无认证、CPU 延迟等。
- 版本号统一升到 `1.0.0`：
  - `pyproject.toml`
  - `src/knowresearch/__init__.py`
  - API `FastAPI(version=...)`
- 更新 `DEFINITION_OF_DONE.md` 的“当前状态”与最终验收清单。
- 退出条件：文档描述与代码 / 报告一致。

### T3.4 合并与发布

- 按已确认策略：**v1.0 保持在 `rag-only` 分支，不合并 `main`**；
- 推送 `rag-only` 分支；
- 在 `rag-only` 上打 tag `v1.0.0`，写 Release Notes（功能、指标、已知限制、启动方式）；
- 退出条件：远端可见 tag 与 Release；CI 绿；`git status` 干净。
- 当前状态：本地提交与 tag 已完成。首次 GitHub Actions 因测试依赖本地语料失败，
  已改为校验 `corpus_manifest.json` 并在干净 worktree 验证通过；当前网络无法稳定访问
  github.com:443，修复提交与 tag 尚未推送，CI 待重跑。

### T3.5 最终验收

按 `DEFINITION_OF_DONE.md` 第 8 节逐项勾选，并保留：
- 三份评估报告摘要；
- 集成测试与离线测试输出；
- 端到端验收记录；
- 20 条人工抽检记录。

全部通过 = v1.0 开发完成。

---

## 5. 依赖与风险

| 依赖 / 风险 | 影响 | 应对 |
|---|---|---|
| Docker Desktop 当前未启动 | M2 集成测试无法开始 | 需要你启动并允许 `docker compose up` |
| DeepSeek / VLM API Key 与额度 | v2 端到端跑不起来 | `.env` 中已配置，先确认可用；v2 全量约 20 分钟 |
| 评估语料不入库 | 他人无法直接复现指标 | 提供 manifest + 导入命令；文档写明需自备同一批论文 |
| v2 无答案准确率可能低于门槛 | M2 需额外修复时间 | 先测基线，再针对拒答策略做通用修复；不降低门槛 |
| LLM 输出波动 | 指标小幅浮动 | 固定模型、温度与评估脚本；报告中记录日期与配置 |
| 旧 PostgreSQL 卷维度不一致 | 启动或检索报错 | 按 README 备份后重建纯 RAG 库，不动 `data/raw` 与模型目录 |
| CI 与本地环境差异 | M1 验收失败 | CI 跑离线测试 + 内置示例冒烟；不依赖 Secret 与本地论文 |

## 6. 明确不在本次计划内（v1.1+）

- 文档删除 / 覆盖 / 重建索引；
- 扫描件 OCR、Docling / MinerU 版面解析、精确 bbox 裁图；
- 认证、多租户、限流、审计；
- Agent / 工具 / 技能 / 长期记忆 / MCP；
- 高级 RAG（Query Rewrite、GraphRAG、Self-RAG 等）；
- 云部署、Kubernetes、高可用。

## 7. 已确认的执行决定

1. 分支策略：v1.0 保持在 `rag-only`，不合并 `main`；完成后推送 `rag-only` 并打 tag。
2. 示例：仓库内置一份小型合成示例 `data/samples/sample_paper.pdf`，统一用于离线冒烟和端到端验收。
3. 执行顺序：按 M1 → M2 → M3 执行；三个阶段本地均已完成，仅剩远端推送与 CI 确认。
