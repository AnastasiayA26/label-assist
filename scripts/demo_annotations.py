"""Explicit test fixtures for demonstrating metrics/export, never human research data.

Only project IDs prefixed demo- are populated. This module does not run on import.
Every generated project is marked demo=True and every model annotation identifies
itself as demo-fixture-not-inference. Real projects are never queried or modified.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

from annotator.config import ProjectConfig, load_project
from annotator.db import Store

ROOT = Path(__file__).resolve().parents[1]


def _emit(text: str) -> None:
    """Write a command result to stdout; diagnostics go to JSON logs."""
    sys.stdout.write(text + "\n")


FIXTURE_MODEL = "demo-fixture-not-inference"
ANNOTATORS = ("demo-A", "demo-B")
FIXTURE_VERSION = "demo-fixtures-v1"


def _entities(text, *spans):
    return {
        "entities": [
            {
                "start": text.index(surface),
                "end": text.index(surface) + len(surface),
                "label": label,
            }
            for surface, label in spans
        ]
    }


def fixtures():
    """Return original authored examples and conspicuously synthetic answers."""
    common: dict[str, Any] = {
        "model_id": FIXTURE_MODEL,
        "model_revision": FIXTURE_VERSION,
        "prompt_version": FIXTURE_VERSION,
        "demo": True,
    }
    classification = ProjectConfig(
        project_id="demo-classification",
        name="Демонстрация — классификация (тестовые ответы)",
        task="classification",
        labels=["positive", "negative", "neutral"],
        instruction="Демонстрационные тестовые ответы, не человеческий эксперимент. Определите тональность отзыва.",
        **common,
    )
    texts = [
        "Товар отличный, покупкой довольна.",
        "Устройство сломалось в первый день.",
        "Обычная упаковка, ничего особенного.",
        "Доставка быстрая, всё понравилось.",
    ]
    gold = ["positive", "negative", "neutral", "positive"]
    model = ["positive", "positive", "neutral", "negative"]
    first = ["positive", "negative", "neutral", "negative"]
    second = ["positive", "negative", "negative", "positive"]
    classes = [
        {
            "text": text,
            "gold": {"label": expected},
            "model": {"label": hint},
            "answers": {ANNOTATORS[0]: {"label": a}, ANNOTATORS[1]: {"label": b}},
            "adjudication": {"label": "neutral"} if index == 2 else None,
        }
        for index, (text, expected, hint, a, b) in enumerate(zip(texts, gold, model, first, second))
    ]
    types = load_project(ROOT / "project/ner.yaml")
    ner_config = ProjectConfig(
        project_id="demo-ner-types",
        name="Демонстрация — NER, 100 типов (тестовые ответы)",
        task="ner",
        labels=types.labels,
        label_names=types.label_names,
        group_names=types.group_names,
        instruction="Демонстрационные тестовые ответы, не человеческий эксперимент. Выделите имена и выберите подробный тип.",
        **common,
    )
    first_text = "Анна работает в Яндексе."
    second_text = "Иван живёт в Москве."
    third_text = "Сегодня идёт дождь."
    full_first = _entities(first_text, ("Анна", "PER.other"), ("Яндексе", "ORG.company"))
    full_second = _entities(second_text, ("Иван", "PER.other"), ("Москве", "LOC.city"))
    empty: dict[str, Any] = {"entities": []}
    ner = [
        {
            "text": first_text,
            "gold": full_first,
            "model": full_first,
            "answers": {
                ANNOTATORS[0]: full_first,
                # Same names, another detailed type: a disagreement only below the group level.
                ANNOTATORS[1]: _entities(
                    first_text, ("Анна", "PER.other"), ("Яндексе", "ORG.other")
                ),
            },
        },
        {
            "text": second_text,
            "gold": full_second,
            "model": _entities(second_text, ("Иван", "PER.other")),
            "answers": {ANNOTATORS[0]: full_second, ANNOTATORS[1]: full_second},
        },
        {
            "text": third_text,
            "gold": empty,
            "model": empty,
            "answers": {ANNOTATORS[0]: empty, ANNOTATORS[1]: empty},
        },
    ]
    return [(classification, classes), (ner_config, ner)]


def seed_demo(store: Store) -> dict:
    """Idempotently seed two isolated demonstration projects.

    Existing original answers are immutable and are not replaced. If a human
    subsequently adds items to a demo project, this function does not generate
    fixture labels for those new items. Config collisions raise instead of
    overwriting another project definition.
    """
    summary: dict[str, Any] = {
        "annotation_source": "synthetic_test_fixtures_not_human_experiment",
        "projects": {},
    }
    for config, rows in fixtures():
        assert config.project_id.startswith("demo-") and config.demo
        store.init_project(config)
        imported = store.import_items(
            config.project_id,
            [
                {
                    "text": row["text"],
                    "gold": row["gold"],
                    "external_id": f"{FIXTURE_VERSION}:{config.project_id}:{idx}",
                }
                for idx, row in enumerate(rows)
            ],
        )
        by_text = {row["text"]: row for row in rows}
        with closing(store.connect()) as connection:
            items = [
                dict(row)
                for row in connection.execute(
                    "SELECT id,text FROM item WHERE project_id=? ORDER BY id", (config.project_id,)
                )
            ]
        fixture_items = {item["text"]: item["id"] for item in items if item["text"] in by_text}
        for text, item_id in fixture_items.items():
            store.save_model(item_id, by_text[text]["model"], FIXTURE_MODEL, FIXTURE_VERSION)
        for annotator_index, annotator in enumerate(ANNOTATORS):
            while True:
                item = store.claim_next(config.project_id, annotator)
                if item is None:
                    break
                fixture = by_text.get(item["text"])
                if fixture is None:
                    store.release_assignment(item["id"], annotator)
                    break
                # Deliberate fixture constants, not measured annotation speed.
                store.save_annotation(
                    item["id"],
                    annotator,
                    fixture["answers"][annotator],
                    duration_seconds=10.0 + annotator_index * 2,
                    hint_shown=True,
                )
        disputes = {row["id"] for row in store.disagreements(config.project_id)}
        for row in rows:
            item_id = fixture_items[row["text"]]
            if row.get("adjudication") is not None and item_id in disputes:
                store.adjudicate(item_id, "demo-arbiter", row["adjudication"])
        summary["projects"][config.project_id] = {
            "imported": imported,
            **store.stats(config.project_id),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=os.getenv("LABEL_DB", "data/annotations.sqlite3"))
    args = parser.parse_args()
    result = seed_demo(Store(args.db))
    _emit(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
