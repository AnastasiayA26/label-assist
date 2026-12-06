"""Seed authored practice texts and separate, explicitly marked demo fixtures.

The working projects (news-topics, ner-types) get the practice texts, the sample documents from
data/examples/files and the model hints stored in data/examples/hints, so the annotation queue
and the statistics are not empty on first start. Every step is idempotent: texts already in a
project are skipped and a hint is added only to a text that has no model answer yet.
"""

import json
import logging
import os
from hashlib import sha256
from pathlib import Path
from typing import Any

from annotator.config import load_project
from annotator.db import Store
from annotator.documents import read_document
from annotator.logging_config import configure_logging

LOG = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
# Project file -> practice JSONL files (with gold) and sample documents (without gold).
PRACTICE: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "news": (
        ("news.jsonl", "ru-eval-news.jsonl", "documents-news.jsonl"),
        ("news-ru.txt", "report-ru.pdf", "science-en.pdf"),
    ),
    "ner": (
        ("ner.jsonl", "ru-eval-ner.jsonl", "documents-ner.jsonl"),
        ("letter-ru.docx", "news-ru.txt", "report-ru.pdf"),
    ),
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def practice_records(name: str, root: Path = ROOT) -> list[dict[str, Any]]:
    """Texts of one working project: practice JSONL rows, then the sample documents."""
    examples = root / "data/examples"
    jsonl, documents = PRACTICE[name]
    records = [record for file in jsonl for record in read_jsonl(examples / file)]
    for file in documents:
        path = examples / "files" / file
        records.append({"text": read_document(path.read_bytes(), file), "external_id": file})
    return records


def text_hash(text: str) -> str:
    return sha256(text.encode()).hexdigest()


def apply_hints(store: Store, project_id: str, hints: list[dict[str, Any]]) -> int:
    """Store saved model answers for texts that have none; return how many were added."""
    by_hash = {hint["text_sha256"]: hint for hint in hints}
    added = 0
    for item in store.pending_model_items(project_id):
        hint = by_hash.get(text_hash(item["text"]))
        if hint is None:
            continue
        try:
            store.save_model(
                item["id"],
                hint["label"],
                hint["model_id"],
                hint["prompt_version"],
                uncertainty=hint.get("uncertainty", 0.0),
                alternatives=hint.get("alternatives"),
            )
        except ValueError as exc:  # The project's labels changed since the hints were made.
            LOG.warning(
                "Skipped a stored hint",
                extra={"event": "hint_skipped", "project_id": project_id, "error": str(exc)},
            )
            continue
        added += 1
    return added


def seed_practice(store: Store, root: Path = ROOT) -> dict[str, dict[str, int]]:
    """Create the working projects if needed, add missing texts and stored hints."""
    existing = {p["project_id"] for p in store.list_projects()}
    result = {}
    for name in PRACTICE:
        config = load_project(root / "project" / f"{name}.yaml")
        if config.project_id not in existing:
            store.init_project(config)
        added = store.import_items(config.project_id, practice_records(name, root))
        hints_path = root / "data/examples/hints" / f"{config.project_id}.jsonl"
        hints = read_jsonl(hints_path) if hints_path.exists() else []
        result[config.project_id] = {
            "texts_added": added,
            "hints_added": apply_hints(store, config.project_id, hints),
        }
    return result


def seed_news20(store: Store, snapshot: Path) -> bool:
    """Copy the bundled news project once, keeping local edits and unrelated projects."""
    source_id = project_id = "demo-news20"
    with store.transaction() as conn:
        existing = conn.execute(
            "SELECT config_json FROM project WHERE project_id=?", (project_id,)
        ).fetchone()
        if existing:
            previous = json.loads(existing["config_json"])
            if not (
                previous.get("demo") is True
                and set(previous.get("labels", [])) == {"World", "Sports", "Business", "Sci/Tech"}
                and previous.get("suggestions", 1) == 1
            ):
                return False
            # Keep every review of the old schema; publish the new sample separately.
            project_id = "demo-news20-topics"
            if conn.execute("SELECT 1 FROM project WHERE project_id=?", (project_id,)).fetchone():
                return False
        conn.execute(
            "ATTACH DATABASE ? AS sample",
            (snapshot.resolve(strict=True).as_uri() + "?mode=ro&immutable=1",),
        )
        row = conn.execute(
            "SELECT config_json, created_at FROM sample.project WHERE project_id=?", (source_id,)
        ).fetchone()
        if row is None or json.loads(row["config_json"]).get("demo") is not True:
            raise ValueError("The news sample must contain the demo-news20 demonstration project")
        definition = json.loads(row["config_json"])
        definition["project_id"] = project_id
        if project_id != source_id:
            definition["name"] = "Демо — 20 новостей RU/EN (20 тем, учебные разметчики)"
        conn.execute(
            "INSERT INTO project(project_id,config_json,created_at) VALUES (?,?,?)",
            (project_id, json.dumps(definition, ensure_ascii=False), row["created_at"]),
        )
        conn.execute(
            """INSERT INTO main.item(project_id,text,text_hash,external_id,gold_json,condition,created_at)
               SELECT ?,text,text_hash,external_id,gold_json,condition,created_at
               FROM sample.item WHERE project_id=? ORDER BY id""",
            (project_id, source_id),
        )
        # Local SQLite row IDs can differ from the IDs in the bundled snapshot.
        for table, columns in (
            ("assignment", ("annotator", "assigned_at", "completed_at")),
            (
                "annotation",
                (
                    "annotator",
                    "label_json",
                    "source",
                    "created_at",
                    "duration_seconds",
                    "hint_shown",
                    "hint_accepted",
                    "model_id",
                    "prompt_version",
                    "uncertainty",
                    "hint_snapshot_json",
                    "alternatives_json",
                ),
            ),
            ("adjudication", ("arbitrator", "label_json", "created_at")),
        ):
            target_columns = ", ".join(columns)
            source_columns = ", ".join(f"r.{c}" for c in columns)
            conn.execute(
                f"""INSERT INTO main.{table}(item_id, {target_columns})
                    SELECT dest.id, {source_columns} FROM sample.{table} AS r
                    JOIN sample.item AS src ON src.id=r.item_id
                    JOIN main.item AS dest
                      ON dest.project_id=? AND dest.text_hash=src.text_hash
                    WHERE src.project_id=? ORDER BY r.item_id""",
                (project_id, source_id),
            )
    return True


if __name__ == "__main__":
    configure_logging()
    if os.environ.get("SKIP_DEMO") != "1":
        root = ROOT
        store = Store(os.environ.get("LABEL_DB", "data/annotations.sqlite3"))
        LOG.info(
            "Practice texts ready",
            extra={"event": "practice_seeded", "result": seed_practice(store)},
        )
        from demo_annotations import seed_demo

        LOG.info("Demo fixtures ready", extra={"event": "demo_seeded", "result": seed_demo(store)})
        if seed_news20(store, root / "data/examples/news20/news20.sqlite3"):
            LOG.info("News review sample ready", extra={"event": "news20_seeded"})
