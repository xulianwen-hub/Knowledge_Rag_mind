"""纯 RAG 项目的统一配置。"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field


_env_file = Path(__file__).resolve().parents[3] / ".env"
load_dotenv(_env_file)


def _env(key: str, default: str) -> str:
    value = os.getenv(key, default)
    if value is None or not value.strip():
        raise ValueError(f"缺少配置: {key}")
    return value.strip()


def _env_bool(key: str, default: bool = False) -> bool:
    value = os.getenv(key)
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class LLMConfig(BaseModel):
    """OpenAI 兼容聊天模型配置。

    api_key 允许为空：离线测试 / 演示模式不应因为缺少外部 Key 而无法导入配置；
    真正的缺失在非 demo 模式构建 LLM 时给出明确错误。
    """

    api_key: str = Field(
        default_factory=lambda: os.getenv("DEEPSEEK_API_KEY", "").strip()
    )
    base_url: str = Field(
        default_factory=lambda: _env(
            "DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"
        )
    )
    model: str = Field(
        default_factory=lambda: _env("DEEPSEEK_MODEL", "deepseek-chat")
    )


class VLMConfig(BaseModel):
    """OpenAI 兼容多模态模型配置。"""

    api_key: str = Field(default_factory=lambda: os.getenv("VLM_API_KEY", "").strip())
    base_url: str = Field(
        default_factory=lambda: _env(
            "VLM_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
    )
    model: str = Field(
        default_factory=lambda: _env("VLM_MODEL", "qwen-vl-plus")
    )


class EmbeddingConfig(BaseModel):
    model_name: str = Field(
        default_factory=lambda: _env(
            "EMBEDDING_MODEL_NAME", "BAAI/bge-base-zh-v1.5"
        )
    )
    model_dir: str = Field(
        default_factory=lambda: _env("EMBEDDING_MODEL_DIR", "./models/embedding")
    )
    dimension: int = Field(
        default_factory=lambda: int(_env("EMBEDDING_DIMENSION", "768"))
    )


class RerankerConfig(BaseModel):
    model_name: str = Field(
        default_factory=lambda: _env(
            "RERANKER_MODEL_NAME", "BAAI/bge-reranker-base"
        )
    )
    model_dir: str = Field(
        default_factory=lambda: _env("RERANKER_MODEL_DIR", "./models/reranker")
    )


class DataConfig(BaseModel):
    raw_dir: str = Field(
        default_factory=lambda: _env("DATA_RAW_DIR", "./data/raw")
    )
    processed_dir: str = Field(
        default_factory=lambda: _env("DATA_PROCESSED_DIR", "./data/processed")
    )
    index_dir: str = Field(
        default_factory=lambda: _env("DATA_INDEX_DIR", "./data/index")
    )


class StorageConfig(BaseModel):
    database_url: str = Field(
        default_factory=lambda: _env(
            "DATABASE_URL", "sqlite:///./data/knowresearch.db"
        )
    )
    postgres_url: str = Field(
        default_factory=lambda: _env(
            "POSTGRES_URL",
            "postgresql+psycopg2://knowresearch:knowresearch@localhost:5432/knowresearch_rag",
        )
    )
    redis_url: str = Field(
        default_factory=lambda: _env(
            "REDIS_URL", "redis://localhost:6379/0"
        )
    )
    file_storage_dir: str = Field(
        default_factory=lambda: _env(
            "FILE_STORAGE_DIR", "./data/files"
        )
    )


class LogConfig(BaseModel):
    level: str = Field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))
    dir: str = Field(default_factory=lambda: _env("LOG_DIR", "./logs"))


class AppConfig(BaseModel):
    demo_mode: bool = Field(
        default_factory=lambda: _env_bool("DEMO_MODE", False)
    )


class Settings(BaseModel):
    llm: LLMConfig = Field(default_factory=LLMConfig)
    vlm: VLMConfig = Field(default_factory=VLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    log: LogConfig = Field(default_factory=LogConfig)
    app: AppConfig = Field(default_factory=AppConfig)


settings = Settings()
