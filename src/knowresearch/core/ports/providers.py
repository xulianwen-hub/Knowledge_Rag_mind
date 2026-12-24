"""RAG 模型提供商端口：LLM / Embedding / Reranker。"""

from abc import ABC, abstractmethod
from typing import Any, Iterator


class VLMProvider(ABC):
    """视觉语言模型端口：文本 + 图像多模态生成。"""

    @abstractmethod
    def generate_with_messages(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> str:
        """多模态消息生成。

        messages 采用 OpenAI 兼容格式，content 可以是字符串或内容块列表，
        内容块包含 text 与 image_url。
        """


class EmbeddingProvider(ABC):
    """文本向量化端口。

    文档和查询可能走不同的编码策略（对称 vs 非对称 embedding），
    所以拆成 embed_documents 和 embed_query 两个方法。
    """

    @property
    @abstractmethod
    def dimension(self) -> int:
        """向量维度，建索引时需要。"""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """批量向量化文档片段。"""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """向量化查询语句。"""


class RerankerProvider(ABC):
    """重排端口：对召回的候选片段按相关性打分排序。"""

    @abstractmethod
    def rerank(
        self,
        query: str,
        documents: list[str],
        top_k: int = 5,
    ) -> list[tuple[int, float]]:
        """重排。

        Args:
            query: 查询语句
            documents: 候选文档文本列表
            top_k: 返回前 k 个

        Returns:
            list of (原文档索引, 相关性分数)，按分数降序
        """


class LLMProvider(ABC):
    """大语言模型端口：文本生成。"""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        """单次生成。"""

    @abstractmethod
    def generate_with_messages(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        """多轮对话生成。messages 格式：[{"role": "user"/"assistant"/"system", "content": "..."}]"""

    def stream_with_messages(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> Iterator[str]:
        """流式生成，逐块 yield 文本增量。

        默认回退为非流式生成后逐字符产出，保证所有子类都能用于流式场景。
        真实适配器（如 DeepSeekLLM）应重写为 token 级流式以获得真正的低延迟。
        """
        full = self.generate_with_messages(messages, temperature, max_tokens)
        for ch in full:
            yield ch
