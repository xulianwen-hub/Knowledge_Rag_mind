"""评估集 schema。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class EvalEvidence(BaseModel):
    """一条可接受答案的证据定位（文档 + 页码 + chunk + 原文片段）。"""

    document_title: str
    page: int = 0
    chunk_id: str = ""
    quote: str = ""


class EvalCase(BaseModel):
    """一条评估样本。"""

    id: str
    question: str
    category: Literal[
        "factual",
        "method",
        "survey",
        "comparison",
        "unanswerable",
    ]
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    should_answer: bool = True
    expected_document_titles: list[str] = Field(default_factory=list)
    expected_evidence: list[EvalEvidence] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)
    reference_answer: str = ""
    tags: list[str] = Field(default_factory=list)
    history: list[dict[str, str]] = Field(default_factory=list)
    notes: str = ""
