"""Seed authored practice texts and separate, explicitly marked demo fixtures."""

import json
import logging
import os
from pathlib import Path

from annotator.config import load_project
from annotator.db import Store
from annotator.logging_config import configure_logging

LOG = logging.getLogger(__name__)


def seed_news20(store: Store, snapshot: Path) -> bool:
    """Copy the bundled news project once, keeping local edits and unrelated projects."""
    project_id = "demo-news20"
    with store.transaction() as conn:
        if conn.execute("SELECT 1 FROM project WHERE project_id=?", (project_id,)).fetchone():
            return False
        conn.execute(
            "ATTACH DATABASE ? AS sample",
            (snapshot.resolve(strict=True).as_uri() + "?mode=ro&immutable=1",),
        )
        row = conn.execute(
            "SELECT config_json, created_at FROM sample.project WHERE project_id=?", (project_id,)
        ).fetchone()
        if row is None or json.loads(row["config_json"]).get("demo") is not True:
            raise ValueError("The news sample must contain the demo-news20 demonstration project")
        conn.execute(
            "INSERT INTO project(project_id,config_json,created_at) VALUES (?,?,?)",
            (project_id, row["config_json"], row["created_at"]),
        )
        conn.execute(
            """INSERT INTO main.item(project_id,text,text_hash,external_id,gold_json,condition,created_at)
               SELECT project_id,text,text_hash,external_id,gold_json,condition,created_at
               FROM sample.item WHERE project_id=? ORDER BY id""",
            (project_id,),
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
                      ON dest.project_id=src.project_id AND dest.text_hash=src.text_hash
                    WHERE src.project_id=? ORDER BY r.item_id""",
                (project_id,),
            )
    return True


if __name__ == "__main__":
    configure_logging()
    if os.environ.get("SKIP_DEMO") != "1":
        root = Path(__file__).resolve().parents[1]
        store = Store(os.environ.get("LABEL_DB", "data/annotations.sqlite3"))
        existing = {p["project_id"] for p in store.list_projects()}
        for name in ("news", "ner"):
            config = load_project(root / "project" / f"{name}.yaml")
            if config.project_id in existing:
                continue
            store.init_project(config)
            records = [
                json.loads(line)
                for line in (root / "data/examples" / f"{name}.jsonl").read_text().splitlines()
                if line.strip()
            ]
            store.import_items(config.project_id, records)
            LOG.info(
                "Practice texts ready",
                extra={
                    "event": "practice_seeded",
                    "project_id": config.project_id,
                    "items": len(records),
                },
            )
        from demo_annotations import seed_demo

        LOG.info("Demo fixtures ready", extra={"event": "demo_seeded", "result": seed_demo(store)})
        if seed_news20(store, root / "data/examples/news20/news20.sqlite3"):
            LOG.info("News review sample ready", extra={"event": "news20_seeded"})
