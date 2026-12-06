"""Measure Russian sample predictions using the configured model and a temporary SQLite DB."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from annotator.config import load_llm_settings, load_project
from annotator.db import Store
from annotator.importers import read_records
from annotator.prelabel import prelabel
from annotator.reports import build_report


def _emit(text: str) -> None:
    """Write a command result to stdout; diagnostics go to JSON logs."""
    sys.stdout.write(text + "\n")


def evaluate(store: Store, task: str, data_dir: Path) -> dict[str, Any]:
    config = load_project(Path("project") / f"{task}.yaml")
    dataset = data_dir / f"ru-eval-{task}.jsonl"
    store.init_project(config)
    added = store.import_items(config.project_id, read_records(dataset))
    run = prelabel(store, config.project_id)
    metrics = build_report(store, config.project_id)["gold_quality"]["model"]
    with closing(store.connect()) as conn:
        rows = list(
            conn.execute(
                """SELECT i.external_id, i.gold_json, a.label_json FROM item i
                LEFT JOIN annotation a ON a.item_id=i.id AND a.source='model'
                WHERE i.project_id=? ORDER BY i.id""",
                (config.project_id,),
            )
        )
    observations = [
        {
            "id": row["external_id"],
            "gold": json.loads(row["gold_json"]),
            "prediction": json.loads(row["label_json"]) if row["label_json"] else None,
        }
        for row in rows
    ]
    return {
        "dataset": dataset.as_posix(),
        "sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "task": config.task,
        "prompt_version": config.prompt_version,
        "input_count": added,
        "valid_predictions": run["succeeded"],
        "errors": run["errors"],
        "metrics_on_valid": metrics,
        "observations": observations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/examples"))
    args = parser.parse_args()
    settings = load_llm_settings()
    with tempfile.TemporaryDirectory(prefix="ru-evaluation-") as directory:
        store = Store(Path(directory) / "evaluation.sqlite3")
        result = {
            "started_utc": datetime.now(UTC).isoformat(),
            "model": settings.model,
            "source": "authored Russian examples with reference labels fixed before prediction",
            "model_parameters": {"temperature": 0.0, "json_mode": settings.json_mode},
            "datasets": [evaluate(store, task, args.data_dir) for task in ("news", "ner")],
        }
    _emit(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
