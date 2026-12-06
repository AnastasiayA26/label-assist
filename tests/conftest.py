"""Fixtures shared by several test modules.

The model server is never contacted: `llm_env` points the OpenAI-compatible client
at http://llm.test/v1, which tests mock with respx.
"""

from __future__ import annotations

import pytest

from annotator.config import ProjectConfig

LLM_BASE_URL = "http://llm.test/v1"


@pytest.fixture
def llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Configure the model client the same way docker-compose.yml does, but for a mock."""
    monkeypatch.setenv("OPENAI_BASE_URL", LLM_BASE_URL)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "qwen2.5:1.5b")


@pytest.fixture
def ner_config() -> ProjectConfig:
    return ProjectConfig(
        project_id="ner",
        name="NER",
        task="ner",
        labels=["PER", "ORG", "LOC", "MISC"],
        instruction="Выделите имена, организации и места.",
    )


@pytest.fixture
def news_config() -> ProjectConfig:
    return ProjectConfig(
        project_id="news",
        name="Новости",
        task="classification",
        labels=["World", "Sports", "Business", "Sci/Tech"],
        instruction="Выберите тему новости.",
    )
