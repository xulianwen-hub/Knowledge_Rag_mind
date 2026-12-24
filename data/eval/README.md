# RAG 评估集

## v1：qa_set.jsonl

`qa_set.jsonl` 包含 30 条科研问答样本，用于评估检索命中、排序与引用质量：

- 事实题
- 方法题
- 综述题
- 多文档对比题
- 无答案问题

运行生产模式评估：

```powershell
python scripts\run_eval.py
```

评估报告默认写入 `data/eval/reports/`，包含 Hit Rate、Recall@K、MRR、
nDCG@10、引用准确率、失败率和延迟指标。

## v2：qa_set_v2.jsonl

`qa_set_v2.jsonl` 是带 **chunk / 页码级证据真值** 的 90 条评估集，专门用于
验证“检索到正确证据”的能力，而不只是“最终引用了正确文档”。

构成：

| 类型 | 数量 | 说明 |
|---|---|---|
| 单文档事实/方法题 | 48 | 来自 48 篇论文的不同 chunk；其中 8 条为同一文档的第二题 |
| 单文档综述题 | 10 | 来自综述/研究进展类论文 |
| 多文档对比题 | 10 | 每题需要同时命中两篇文档 |
| 域内近似无答案 | 17 | 问题与语料主题相关，但全库不存在可回答证据 |
| 域外无答案 | 5 | 沿用 v1 的域外基线题 |

每条应回答问题都带有 `expected_evidence`：

```json
{
  "document_title": "论文文件名.pdf",
  "page": 4,
  "chunk_id": "当前索引中的 chunk id",
  "quote": "证据原文片段（按空白规范化后可在 chunk 中找到）"
}
```

- `expected_document_titles` 仍然是文档级真值；多文档对比题有两个文档。
- `expected_evidence` 是新增的 chunk / 页码级真值，`quote` 用于跨重建索引时兜底匹配。
- `chunk_id` 随重建索引会变化；`quote` 与 `page` 是可长期复核的字段。
- `reference_answer` 是简短的参考答案，`tags` 记录题型/语言/近似无答案等属性。
- 无答案样本不设置 `expected_document_titles` 与 `expected_evidence`。

### 运行 v2

```powershell
python scripts\run_eval.py --eval-path data\eval\qa_set_v2.jsonl
```

报告除了原有文档级指标外，还会增加：

- `chunk_recall`：期望证据 chunk 在送入生成阶段的 top chunks 中被召回的比例。
- `page_recall`：期望证据页在送入生成阶段的 top chunks 中被召回的比例。

这两个指标取自 trace 中实际送入生成阶段的 citations；没有 trace 时回退到
`Answer.citations`。它们由 `EvaluationRunner` 计算，报告会写入
`data/eval/reports/`。

### 只评估检索（不经过生成）

如果要单独验证召回能力、排除生成阶段干扰，可运行：

```powershell
python scripts\run_retrieval_eval.py
```

它对同一批 v2 应回答样本分别评估 dense、BM25、hybrid、hybrid + reranker 四个
阶段，并报告文档召回、证据 chunk 召回、证据页召回（@5 / @10）与各阶段耗时。
报告同样写入 `data/eval/reports/`。

### 评估语料与复现

- 评估语料不入库；`data/eval/corpus_manifest.json` 记录源文件的文件名、SHA256
  与去重信息（62 个文件，61 篇唯一文档）。
- 复现 v2 指标需要把同一批论文放入 `data/processed/`，然后全量导入：

  ```powershell
  python scripts\seed.py --all
  ```

- 如果只是快速演示，使用默认的 `python scripts\seed.py --limit 3` 即可。
- 评估库中的文档数、chunk 数变化后，`chunk_id` 可能变化；v2 的 `quote` 字段
  用于跨重建索引兜底匹配证据。

### 构建与校验

v2 由 [scripts/build_eval_v2.py](../../scripts/build_eval_v2.py) 生成，支持断点续跑：

```powershell
python scripts\build_eval_v2.py --stage prepare
python scripts\build_eval_v2.py --stage singles
python scripts\build_eval_v2.py --stage comparisons
python scripts\build_eval_v2.py --stage nearmiss
python scripts\build_eval_v2.py --stage assemble
```

构建时的约束：

1. 证据来自单页章节的 chunk（`page_start == page_end`），页码即真实页，避免
   长章节的页码歧义。
2. 题目去标题化：不包含论文完整标题、作者名、期刊/年份/页码，不包含
   “本文/该论文/片段/两段材料”等依赖上下文的指代。
3. 每道答案题都通过一次独立的 LLM 审核：仅凭给定片段能否明确回答、
   问题是否自包含、参考答案是否被片段支持；对比题还要求两段证据缺一不可。
4. 域内近似无答案题同时要求：条件关键词在全库 chunk 中共现次数为 0，
   且检索 top10 片段经 LLM 审核无法回答。
5. 页码为 0 的 Word 文档（`Unmanned_Underwater_Vehicle_Drag_Prediction_Model.docx`）
   没有页级真值，未纳入 v2。

统计与构建结果见 `data/eval/v2_stats.json`；原始候选、生成缓存与拒绝原因保留
在 `data/eval/v2_plan.json` 和 `data/eval/v2_*_cache.jsonl`。
