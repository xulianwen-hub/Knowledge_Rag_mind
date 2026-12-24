"""会话历史存储端口。"""

from abc import ABC, abstractmethod


class SessionStorePort(ABC):
    """保存多轮 RAG 会话的最近消息与溢出摘要。"""

    @abstractmethod
    def save_messages(
        self,
        session_id: str,
        messages: list[dict[str, str]],
        ttl_seconds: int = 3600,
        summary: str = "",
    ) -> None:
        """保存会话消息和摘要。"""

    @abstractmethod
    def load_messages(self, session_id: str) -> list[dict[str, str]]:
        """加载最近会话消息。"""

    @abstractmethod
    def load_summary(self, session_id: str) -> str:
        """加载历史摘要，不存在时返回空字符串。"""

    @abstractmethod
    def delete_session(self, session_id: str) -> None:
        """删除整个会话。"""
