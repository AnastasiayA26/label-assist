"""Ask the model for hints on the practice texts and store them in data/examples/hints.

Usage (needs OPENAI_BASE_URL and OPENAI_MODEL, e.g. the compose Ollama on 127.0.0.1:11434/v1):
    python scripts/build_hints.py news            # only texts without a stored hint
    python scripts/build_hints.py ner --refresh   # ask again for every text
    OPENAI_MODEL=qwen2.5:1.5b-2t python scripts/build_hints.py news --model-id qwen2.5:1.5b
        # a local tag with the same weights but num_thread 2; record the app's model name

scripts/bootstrap.py copies these hints into the working projects, so the annotation queue shows
hints and «Статистика» compares the model with the gold labels right after the first start.
Hints are keyed by the SHA-256 of the text; model_id and prompt_version record their origin.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from bootstrap import PRACTICE, apply_hints, practice_records, read_jsonl

from annotator.config import load_project
from annotator.db import Store
from annotator.logging_config import configure_logging
from annotator.prelabel import prelabel


def build(name: str, refresh: bool = False, model_id: str | None = None) -> Path:
    config = load_project(ROOT / "project" / f"{name}.yaml")
    output = ROOT / "data/examples/hints" / f"{config.project_id}.jsonl"
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp) / "hints.sqlite3")
        store.init_project(config)
        store.import_items(config.project_id, practice_records(name))
        if output.exists() and not refresh:
            apply_hints(store, config.project_id, read_jsonl(output))
        result = prelabel(store, config.project_id)
        if result["errors"]:
            raise SystemExit(f"Model errors: {result['errors']}")
        with closing(store.connect()) as conn:
            rows = conn.execute(
                """SELECT i.text_hash,i.external_id,a.label_json,a.alternatives_json,
                          a.uncertainty,a.model_id,a.prompt_version
                   FROM annotation a JOIN item i ON i.id=a.item_id
                   WHERE a.source='model' ORDER BY i.id"""
            ).fetchall()
    hints = [
        {
            "text_sha256": row["text_hash"],
            "external_id": row["external_id"],
            "label": json.loads(row["label_json"]),
            "alternatives": json.loads(row["alternatives_json"])
            if row["alternatives_json"]
            else None,
            "uncertainty": row["uncertainty"],
            "model_id": model_id or row["model_id"],
            "prompt_version": row["prompt_version"],
        }
        for row in rows
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(hint, ensure_ascii=False) + "\n" for hint in hints), encoding="utf-8"
    )
    return output


if __name__ == "__main__":
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("project", choices=sorted(PRACTICE))
    parser.add_argument("--refresh", action="store_true", help="ask again for every text")
    parser.add_argument("--model-id", help="model name to record, if OPENAI_MODEL is a local alias")
    args = parser.parse_args()
    build(args.project, args.refresh, args.model_id)
