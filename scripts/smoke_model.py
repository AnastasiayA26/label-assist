"""Real-model smoke check, isolated from all user annotation data."""

import json
import sys
import tempfile
from pathlib import Path

from annotator.config import load_project
from annotator.db import Store
from annotator.logging_config import configure_logging
from annotator.prelabel import prelabel


def _emit(text: str) -> None:
    """Write a command result to stdout; diagnostics go to JSON logs."""
    sys.stdout.write(text + "\n")


if __name__ == "__main__":
    configure_logging()
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="annotation-smoke-") as directory:
        store = Store(Path(directory) / "smoke.sqlite3")
        config = load_project(root / "project" / "news.yaml")
        store.init_project(config)
        store.import_items(
            config.project_id, [{"text": "The football team won the championship final."}]
        )
        result = prelabel(store, config.project_id, limit=1)
        item = store.pending_model_items(config.project_id)
        assert result["succeeded"] == 1 and not result["errors"] and not item, result
        _emit(json.dumps(result, indent=2))
