"""Command line interface: label --db DB {init,import,export,report,prelabel}."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .config import load_project
from .db import Store
from .importers import read_records
from .logging_config import configure_logging

LOG = logging.getLogger(__name__)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Human-confirmed LLM text annotation")
    result.add_argument("--db", default=os.getenv("LABEL_DB", "data/annotations.sqlite3"))
    sub = result.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="Initialize a YAML project")
    init.add_argument("config")
    imp = sub.add_parser("import", help="Import JSONL or CSV with a text column")
    imp.add_argument("project")
    imp.add_argument("file")
    imp.add_argument(
        "--experiment", action="store_true", help="Assign balanced fixed with/without hint groups"
    )
    exp = sub.add_parser("export", help="Export completed consensus or all raw annotations")
    exp.add_argument("project")
    exp.add_argument("output")
    exp.add_argument("--format", choices=["jsonl", "csv", "parquet", "conll"], default="jsonl")
    exp.add_argument("--policy", choices=["consensus", "all"], default="consensus")
    report = sub.add_parser("report", help="Report agreement and timing as JSON")
    report.add_argument("project")
    report.add_argument("--output", help="Optional JSON report file")
    model = sub.add_parser(
        "prelabel", help="Run OpenAI-compatible LLM prelabeling via OPENAI_BASE_URL/OPENAI_MODEL"
    )
    model.add_argument("project")
    model.add_argument("--limit", type=int)
    model.add_argument(
        "--active",
        action="store_true",
        help="Use two-prompt disagreement as an uncertainty heuristic",
    )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging()
    args = parser().parse_args(argv)
    try:
        store = Store(args.db)
        if args.command == "init":
            config = load_project(args.config)
            store.init_project(config)
            result: dict[str, Any] = {"project_id": config.project_id, "status": "initialized"}
        elif args.command == "import":
            result = {
                "imported": store.import_items(
                    args.project, read_records(args.file), args.experiment
                )
            }
        elif args.command == "export":
            from .exporters import export_data

            result = {
                "exported": export_data(store, args.project, args.output, args.format, args.policy),
                "path": args.output,
            }
        elif args.command == "report":
            from .reports import build_report

            result = build_report(store, args.project)
            if args.output:
                path = Path(args.output)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8",
                )
        else:
            from .prelabel import prelabel

            result = prelabel(store, args.project, limit=args.limit, active=args.active)
        sys.stdout.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        sys.stdout.flush()
        if args.command == "prelabel" and result.get("errors"):
            return 1
        return 0
    except (ValueError, OSError) as exc:
        LOG.error(
            "CLI command failed",
            extra={"event": "cli_error", "command": args.command, "error": str(exc)},
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
