# 内置示例文档

`sample_paper.pdf` 是仓库自带的合成示例论文，仅用于离线冒烟和端到端验收：

- 不包含真实论文数据，可安全分发；
- 覆盖章节标题、正文 chunk、图 / 表 / 公式视觉锚点；
- 被 `scripts/smoke.py` 默认使用，也可通过 `python scripts/smoke.py --path <文档>` 替换。

真实论文请不要提交到本目录（见 `.gitignore` 对 `data/raw`、`data/processed` 的忽略规则）。
