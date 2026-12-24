"""轨迹端口：RAG 问答链路轨迹的存取。

每次问答的召回、重排、上下文组装、生成、引用与阶段耗时都记录成一条轨迹，
用于运行指标、问题排查和评估。
"""

from abc import ABC, abstractmethod
from typing import Any

from knowresearch.core.schemas import Record


class TraceStorePort(ABC):
    """任务轨迹存储端口。"""

    @abstractmethod
    def save(self, trace: Record) -> None:
        """保存一条任务轨迹。"""

    @abstractmethod
    def get(self, trace_id: str) -> Record | None:
        """按 ID 获取轨迹，不存在返回 None。"""

    @abstractmethod
    def list(self, filters: dict[str, Any] | None = None) -> list[Record]:
        """按条件筛选轨迹。filters 匹配 metadata 中的字段。"""

    @abstractmethod
    def delete(self, trace_id: str) -> None:
        """删除轨迹。"""