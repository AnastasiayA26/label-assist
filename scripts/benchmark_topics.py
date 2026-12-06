"""Measure topic (classification) hints of the configured model on a JSONL file with gold labels.

Usage (model server from OPENAI_BASE_URL / OPENAI_MODEL):
    python scripts/benchmark_topics.py data/examples/corpora/benchmarks/sib200.jsonl \
        --project data/examples/corpora/benchmarks/sib200.yaml \
        --output data/metrics/sib200-v2.json

Gentle mode for a laptop: --max-texts 50 --pause 0.5 processes one batch and exits
with code 3; run the same command again to continue from the checkpoint.

Each input line needs "text" and "gold": {"label": ...}; "lang" and "split" are
optional groupings. An invalid answer counts as a wrong label.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx

from annotator.config import load_project
from annotator.logging_config import configure_logging
from annotator.prelabel import OpenAIChatClient, predict_label

LOG = logging.getLogger("benchmark_topics")


def _label(value: dict[str, Any] | None) -> str | None:
    return (value or {}).get("label")


def score(cases: list[dict[str, Any]], labels: list[str]) -> dict[str, Any]:
    """Accuracy and macro-F1 over the project labels; invalid answers are errors."""
    correct = sum(_label(c["gold"]) == _label(c["prediction"]) for c in cases)
    f1s = []
    for label in labels:
        tp = sum(_label(c["gold"]) == label == _label(c["prediction"]) for c in cases)
        fp = sum(_label(c["prediction"]) == label != _label(c["gold"]) for c in cases)
        fn = sum(_label(c["gold"]) == label != _label(c["prediction"]) for c in cases)
        if tp + fp + fn:
            f1s.append(2 * tp / (2 * tp + fp + fn))
    return {
        "n": len(cases),
        "valid": sum(c["prediction"] is not None for c in cases),
        "correct": correct,
        "accuracy": correct / len(cases) if cases else 0.0,
        "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
    }


def summarize(cases: list[dict[str, Any]], labels: list[str]) -> dict[str, Any]:
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        by_lang[case["lang"]].append(case)
    result: dict[str, Any] = {}
    for lang, rows in sorted(by_lang.items()):
        splits: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            splits[row["split"]].append(row)
        result[lang] = {
            "all": score(rows, labels),
            "splits": {name: score(group, labels) for name, group in sorted(splits.items())},
            "mean_seconds": sum(r["seconds"] for r in rows) / len(rows),
        }
    return result


def main(argv: list[str] | None = None) -> int:
    configure_logging("WARNING")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", type=Path)
    parser.add_argument("--project", type=Path, default=Path("project/news.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--max-texts",
        type=int,
        help="Process at most N new texts in this call, then exit with code 3 (run in batches)",
    )
    parser.add_argument(
        "--pause", type=float, default=0.0, help="Seconds to wait between texts (lower CPU load)"
    )
    args = parser.parse_args(argv)
    config = load_project(args.project)
    if config.task != "classification":
        parser.error(f"{args.project} is not a classification project")
    client = OpenAIChatClient()
    rows = [json.loads(line) for line in args.cases.read_text("utf-8").splitlines() if line]
    # Every answer is appended to a checkpoint, so an interrupted run resumes where it stopped.
    checkpoint = args.output.with_suffix(".partial.jsonl")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    done: dict[Any, dict[str, Any]] = {}
    if checkpoint.exists():
        for line in checkpoint.read_text("utf-8").splitlines():
            if line.strip():
                case = json.loads(line)
                done[case["external_id"]] = case
    processed = 0
    with checkpoint.open("a", encoding="utf-8") as sink:
        for row in rows:
            if row.get("external_id") in done:
                continue
            if args.max_texts is not None and processed >= args.max_texts:
                LOG.warning(
                    "Batch finished",
                    extra={"event": "benchmark_batch", "done": len(done), "total": len(rows)},
                )
                return 3
            started = time.monotonic()
            error = None
            try:
                prediction: dict[str, Any] | None = predict_label(config, row["text"], client)
            except (ValueError, TypeError, httpx.HTTPError) as exc:
                prediction, error = None, f"{type(exc).__name__}: {exc}"[:300]
            case = {
                "external_id": row.get("external_id"),
                "lang": row.get("lang", "all"),
                "split": row.get("split", "all"),
                "gold": row["gold"],
                "prediction": prediction,
                "error": error,
                "seconds": round(time.monotonic() - started, 3),
            }
            sink.write(json.dumps(case, ensure_ascii=False) + "\n")
            sink.flush()
            done[case["external_id"]] = case
            processed += 1
            if args.pause:
                time.sleep(args.pause)
    cases = [done[row.get("external_id")] for row in rows]
    report = {
        "model": client.model,
        "base_url": client.base_url,
        "project": str(args.project),
        "prompt_version": config.prompt_version,
        "input": str(args.cases),
        "scoring": "accuracy and macro-F1 over project labels; invalid answer = wrong label",
        "measured_at": time.strftime("%Y-%m-%d"),
        "summary": summarize(cases, config.labels),
        "cases": cases,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    checkpoint.unlink()
    sys.stdout.write(json.dumps(report["summary"], ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
