"""Rebuild the «20 новостей RU/EN» demo snapshot from its text files.

Usage:
    python scripts/build_news20.py                  # rebuild from the stored answers
    python scripts/build_news20.py --refresh-hints  # first ask the model again (needs OPENAI_*)

Inputs, all in data/examples/news20/:
    news.jsonl     texts, sources and the compiler's topic (gold);
    answers.jsonl  the model's ranked topics, two training answers (demo-A, demo-B)
                   and the arbitrator's decision where they disagree.
Outputs: news20.sqlite3 (read-only snapshot copied by scripts/bootstrap.py) and
comparison.csv (the same data as one table). Topics follow project/news.yaml.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from annotator.config import ProjectConfig, load_project
from annotator.db import Store

DIRECTORY = ROOT / "data/examples/news20"
PROJECT_ID = "demo-news20"
ANNOTATORS = ("demo-A", "demo-B")
ARBITRATOR = "demo-arbiter"


def demo_config() -> ProjectConfig:
    base = load_project(ROOT / "project/news.yaml")
    return base.model_copy(
        update={
            "project_id": PROJECT_ID,
            "name": "Демо — 20 новостей RU/EN (учебные разметчики)",
            "demo": True,
            "allow_custom_labels": False,
        }
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def refresh_hints(config: ProjectConfig, news: list[dict[str, Any]], pause: float) -> None:
    """Ask the configured model for ranked topics and store them in answers.jsonl."""
    from annotator.prelabel import OpenAIChatClient, predict_suggestion

    client = OpenAIChatClient()
    answers = {row["external_id"]: row for row in read_jsonl(DIRECTORY / "answers.jsonl")}
    for row in news:
        suggestion = predict_suggestion(config, row["text"], client)
        answers[row["external_id"]]["model"] = {
            "label": suggestion["label"]["label"],
            "alternatives": suggestion["alternatives"],
            "model_id": client.model,
        }
        sys.stderr.write(f"{row['external_id']}: {answers[row['external_id']]['model']}\n")
        time.sleep(pause)
    write_jsonl(DIRECTORY / "answers.jsonl", [answers[row["external_id"]] for row in news])


def build(config: ProjectConfig, news: list[dict[str, Any]], answers: list[dict[str, Any]]) -> Path:
    by_id = {row["external_id"]: row for row in answers}
    if set(by_id) != {row["external_id"] for row in news}:
        raise ValueError("answers.jsonl must have exactly one row per news text")
    temporary = Path(tempfile.mkdtemp(prefix="news20-")) / "news20.sqlite3"
    store = Store(temporary)
    store.init_project(config)
    store.import_items(PROJECT_ID, news)
    for item in store.pending_model_items(PROJECT_ID):
        external_id = _external_id(store, item["id"])
        model = by_id[external_id]["model"]
        store.save_model(
            item["id"],
            {"label": model["label"]},
            model["model_id"],
            config.prompt_version,
            alternatives=model["alternatives"],
        )
    for annotator in ANNOTATORS:
        while (claimed := store.claim_next(PROJECT_ID, annotator)) is not None:
            answer = by_id[_external_id(store, claimed["id"])][annotator]
            # Training answers: no timing was measured and no hint was shown.
            store.save_annotation(claimed["id"], annotator, {"label": answer}, None, False)
    for dispute in store.disagreements(PROJECT_ID):
        decision = by_id[_external_id(store, dispute["id"])].get("adjudication")
        if decision:
            store.adjudicate(dispute["id"], ARBITRATOR, {"label": decision})
    return temporary


def _external_id(store: Store, item_id: int) -> str:
    with closing(store.connect()) as conn:
        return str(
            conn.execute("SELECT external_id FROM item WHERE id=?", (item_id,)).fetchone()[0]
        )


def write_comparison(
    config: ProjectConfig, news: list[dict[str, Any]], answers: list[dict[str, Any]]
) -> None:
    caption = config.caption
    by_id = {row["external_id"]: row for row in answers}
    with (DIRECTORY / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "ID", "Язык", "Издатель", "Дата публикации", "Источник", "Текст для разметки",
                "Тема по версии составителя", "Qwen2.5-1.5B: темы по убыванию",
                "demo-A (учебный ответ)", "demo-B (учебный ответ)", "Статус", "Итоговая тема",
            ]
        )  # fmt: skip
        for row in news:
            answer = by_id[row["external_id"]]
            first, second = answer["demo-A"], answer["demo-B"]
            if first == second:
                status, final = "Согласие разметчиков", first
            elif answer.get("adjudication"):
                status, final = "Решено арбитром", answer["adjudication"]
            else:
                status, final = "Ожидает арбитража", None
            model = [answer["model"]["label"], *answer["model"]["alternatives"]]
            writer.writerow(
                [
                    row["external_id"], row["lang"], row["publisher"], row["date"], row["url"],
                    row["text"], caption(row["gold"]["label"]),
                    "; ".join(caption(label) for label in model), caption(first), caption(second),
                    status, caption(final) if final else "",
                ]
            )  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh-hints", action="store_true")
    parser.add_argument("--pause", type=float, default=1.0, help="Seconds between model calls")
    args = parser.parse_args(argv)
    config = demo_config()
    news = read_jsonl(DIRECTORY / "news.jsonl")
    if args.refresh_hints:
        refresh_hints(config, news, args.pause)
    answers = read_jsonl(DIRECTORY / "answers.jsonl")
    built = build(config, news, answers)
    destination = DIRECTORY / "news20.sqlite3"
    destination.unlink(missing_ok=True)
    with Store(built).transaction() as conn:
        conn.execute("DELETE FROM model_cache")
    with sqlite3.connect(built) as source:
        source.execute("PRAGMA journal_mode=DELETE")
        source.execute("VACUUM INTO ?", (str(destination),))
    write_comparison(config, news, answers)
    sys.stdout.write(f"{destination}: {len(news)} texts\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
