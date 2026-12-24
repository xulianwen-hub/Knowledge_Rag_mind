"""配置与模型构建：无外部 API Key 时离线路径可用。"""

import pytest

from knowresearch.adapters.providers import DeepSeekLLM, DemoLLM
from knowresearch.bootstrap import build_llm
from knowresearch.config import settings
from knowresearch.config.settings import LLMConfig


def test_llm_config_allows_empty_api_key(monkeypatch):
    """Key 缺失不应导致配置类导入 / 实例化失败。"""
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    assert LLMConfig().api_key == ""


def test_build_llm_demo_mode_without_key(monkeypatch):
    monkeypatch.setattr(settings.app, "demo_mode", True)
    monkeypatch.setattr(settings.llm, "api_key", "")
    assert isinstance(build_llm(), DemoLLM)


def test_build_llm_production_requires_key(monkeypatch):
    monkeypatch.setattr(settings.app, "demo_mode", False)
    monkeypatch.setattr(settings.llm, "api_key", "")
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        build_llm()


def test_deepseek_llm_requires_key(monkeypatch):
    monkeypatch.setattr(settings.llm, "api_key", "")
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        DeepSeekLLM()
