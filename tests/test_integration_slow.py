"""Slow integration tests against a live OpenAI-compatible LLM server.

Run: RUN_SLOW_TESTS=1 OPENAI_BASE_URL=http://127.0.0.1:11434/v1 OPENAI_MODEL=qwen2.5:1.5b \
     uv run pytest -m slow --no-cov
"""

from __future__ import annotations

import os

import pytest

from annotator.config import ProjectConfig
from annotator.db import Store
from annotator.prelabel import prelabel

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        os.getenv("RUN_SLOW_TESTS") != "1",
        reason="Set RUN_SLOW_TESTS=1 with OPENAI_BASE_URL and OPENAI_MODEL to call a real model",
    ),
]

NEWS = ProjectConfig(
    project_id="news",
    name="News",
    task="classification",
    labels=["World", "Sports", "Business", "Sci/Tech"],
    instruction="Classify the main topic.",
)
NER = ProjectConfig(
    project_id="ner",
    name="NER",
    task="ner",
    labels=["PER", "ORG", "LOC"],
    instruction="Extract people, organizations and locations.",
)


@pytest.mark.parametrize(
    "text",
    [
        "The national team won the football final after extra time.",
        "Сборная России выиграла финал чемпионата мира по хоккею в овертайме.",
    ],
    ids=["en", "ru"],
)
def test_live_classification(tmp_path, text: str) -> None:
    store = Store(tmp_path / "live.sqlite3")
    store.init_project(NEWS)
    store.import_items("news", [{"text": text}])
    result = prelabel(store, "news", limit=1)
    assert result["succeeded"] == 1, result["errors"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Alice joined Google in London.", {"Alice", "Google", "London"}),
        ("Ольга выступила в Казани.", {"Ольга", "Казани"}),
    ],
    ids=["en", "ru"],
)
def test_live_ner_finds_names(tmp_path, text: str, expected: set[str]) -> None:
    store = Store(tmp_path / "live.sqlite3")
    store.init_project(NER)
    store.import_items("ner", [{"text": text}])
    result = prelabel(store, "ner", limit=1)
    assert result["succeeded"] == 1, result["errors"]
    item = store.claim_next("ner", "checker")
    hint = store.get_hint(item["id"])
    found = {text[e["start"] : e["end"]] for e in hint["label"]["entities"]}
    # A 1.5B model may miss a name; it must find most of them and invent none.
    assert len(found & expected) >= len(expected) - 1
    assert found <= expected
