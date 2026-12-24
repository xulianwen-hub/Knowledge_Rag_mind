"""M7-1 评估集加载和校验测试。"""

import json
from pathlib import Path

import pytest

from knowresearch.core.schemas import EvalCase, EvalEvidence
from knowresearch.evaluation import (
    dataset_stats,
    load_eval_cases,
    validate_eval_cases,
)


ROOT = Path(__file__).resolve().parents[1]
EVAL_PATH = ROOT / "data" / "eval" / "qa_set.jsonl"
EVAL_V2_PATH = ROOT / "data" / "eval" / "qa_set_v2.jsonl"
CORPUS_MANIFEST = ROOT / "data" / "eval" / "corpus_manifest.json"


def _corpus_titles() -> set[str]:
    """评估语料中的文件名。

    优先读取入库的语料清单，这样 CI 不需要本地论文也能做标题校验；
    清单缺失时回退到本地 data/processed。
    """
    if CORPUS_MANIFEST.exists():
        data = json.loads(CORPUS_MANIFEST.read_text(encoding="utf-8"))
        return {
            item["filename"]
            for item in data.get("files", [])
            if item.get("filename")
        }
    processed_dir = ROOT / "data" / "processed"
    if not processed_dir.exists():
        return set()
    return {
        path.name
        for path in processed_dir.iterdir()
        if path.suffix.lower() in {".pdf", ".docx"}
    }


def test_load_eval_set():
    cases = load_eval_cases(EVAL_PATH)
    assert len(cases) == 30
    assert len({case.id for case in cases}) == 30
    validate_eval_cases(cases)


def test_eval_set_stats():
    stats = dataset_stats(load_eval_cases(EVAL_PATH))
    assert stats["total"] == 30
    assert stats["answerable"] == 25
    assert stats["unanswerable"] == 5
    assert stats["by_category"]["comparison"] == 3
    assert stats["by_category"]["unanswerable"] == 5


def test_eval_expected_documents_exist():
    corpus_titles = _corpus_titles()
    if not corpus_titles:
        pytest.skip("缺少评估语料清单和本地论文")
    for case in load_eval_cases(EVAL_PATH):
        for title in case.expected_document_titles:
            assert title in corpus_titles, f"{case.id} 引用了不存在的文档: {title}"


def test_load_eval_v2_set():
    cases = load_eval_cases(EVAL_V2_PATH)
    assert len(cases) == 90
    assert len({case.id for case in cases}) == 90
    validate_eval_cases(cases)

    stats = dataset_stats(cases)
    assert stats["answerable"] == 68
    assert stats["unanswerable"] == 22
    assert stats["with_evidence"] == 68
    assert stats["by_category"]["comparison"] == 10
    assert stats["by_category"]["unanswerable"] == 22

    for case in cases:
        if case.should_answer:
            assert case.expected_evidence
            for evidence in case.expected_evidence:
                assert evidence.page > 0
                assert evidence.chunk_id
                assert evidence.quote
        else:
            assert not case.expected_evidence
            assert {"in_domain_near_miss", "out_of_domain"} & set(case.tags)


def test_eval_v2_expected_documents_exist():
    corpus_titles = _corpus_titles()
    if not corpus_titles:
        pytest.skip("缺少评估语料清单和本地论文")
    for case in load_eval_cases(EVAL_V2_PATH):
        for title in case.expected_document_titles:
            assert title in corpus_titles, f"{case.id} 引用了不存在的文档: {title}"


def test_invalid_case_raises():
    cases = [
        EvalCase(
            id="bad-1",
            question="问题",
            category="factual",
            should_answer=True,
            expected_document_titles=[],
        )
    ]
    with pytest.raises(ValueError):
        validate_eval_cases(cases)


def test_evidence_validation():
    cases = [
        EvalCase(
            id="bad-evidence",
            question="问题",
            category="factual",
            should_answer=True,
            expected_document_titles=["A.pdf"],
            expected_evidence=[
                EvalEvidence(document_title="B.pdf", page=1, quote="x")
            ],
        )
    ]
    with pytest.raises(ValueError):
        validate_eval_cases(cases)


def test_loader_reports_bad_json(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text("{bad json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_eval_cases(path)
