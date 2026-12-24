"""RAG 评估集加载、校验与统计。"""

from __future__ import annotations

import json
from pathlib import Path

from knowresearch.core.schemas import EvalCase


def load_eval_cases(path: str | Path) -> list[EvalCase]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"评估集不存在: {path}")
    cases: list[EvalCase] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                cases.append(EvalCase(**json.loads(line)))
            except Exception as exc:
                raise ValueError(
                    f"评估集第 {line_number} 行解析失败: {exc}"
                ) from exc
    return cases


def validate_eval_cases(cases: list[EvalCase]) -> None:
    errors: list[str] = []
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        errors.append("存在重复的评估样本 id")
    for case in cases:
        if not case.question.strip():
            errors.append(f"{case.id}: question 不能为空")
        if case.should_answer and not case.expected_document_titles:
            errors.append(f"{case.id}: 应回答样本缺少 expected_document_titles")
        if not case.should_answer and case.expected_document_titles:
            errors.append(f"{case.id}: 无答案样本不应设置 expected_document_titles")
        if not case.should_answer and case.expected_evidence:
            errors.append(f"{case.id}: 无答案样本不应设置 expected_evidence")
        for evidence in case.expected_evidence:
            if not evidence.document_title.strip():
                errors.append(f"{case.id}: expected_evidence 缺少 document_title")
            if evidence.page < 0:
                errors.append(f"{case.id}: expected_evidence 页码不能为负数")
            if evidence.document_title not in case.expected_document_titles:
                errors.append(
                    f"{case.id}: 证据文档 {evidence.document_title} "
                    "不在 expected_document_titles 中"
                )
    if errors:
        raise ValueError("; ".join(errors))


def dataset_stats(cases: list[EvalCase]) -> dict:
    by_category: dict[str, int] = {}
    by_difficulty: dict[str, int] = {}
    for case in cases:
        by_category[case.category] = by_category.get(case.category, 0) + 1
        by_difficulty[case.difficulty] = (
            by_difficulty.get(case.difficulty, 0) + 1
        )
    return {
        "total": len(cases),
        "answerable": sum(1 for case in cases if case.should_answer),
        "unanswerable": sum(1 for case in cases if not case.should_answer),
        "with_evidence": sum(1 for case in cases if case.expected_evidence),
        "by_category": by_category,
        "by_difficulty": by_difficulty,
    }
