"""Measure topic (classification) hints of the configured model on a JSONL file with gold labels.

Usage (model server from OPENAI_BASE_URL / OPENAI_MODEL):
    python scripts/benchmark_topics.py data/examples/corpora/benchmarks/sib200.jsonl \
        --project data/examples/corpora/benchmarks/sib200.yaml \
        --output data/metrics/sib200-v2.json

Gentle mode for a laptop: --max-texts 50 --pause 0.5 processes one batch and exits
with code 3; run the same command again to continue from the checkpoint.

Each input line needs "text" and "gold": {"label": ...}; "lang" and "split" are
optional groupings. An invalid answer counts as a wrong label.

Another label scheme: --gold-map maps each gold label to the project labels that count
as correct (e.g. SIB-200 science/technology -> science or technology); texts whose gold
label is not in the map are skipped. The report then gives top-1 accuracy (the model's
first topic) and top-k hit rate (any of its ranked topics), e.g.:
    python scripts/benchmark_topics.py data/examples/corpora/benchmarks/sib200.jsonl \
        --project project/news.yaml \
        --gold-map data/examples/corpora/benchmarks/sib200-to-news-topics.yaml \
        --output data/metrics/sib200-news-topics.json
by_gold_topic shows each gold topic; by_predicted_topic shows, for each first topic the
model gave, how often it was right. Recount a saved report: --rescore REPORT.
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
import yaml

from annotator.config import load_project
from annotator.logging_config import configure_logging
from annotator.prelabel import OpenAIChatClient, predict_suggestion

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


def score_mapped(cases: list[dict[str, Any]], accepted: dict[str, list[str]]) -> dict[str, Any]:
    """Top-1 accuracy and top-k hit rate when several project labels count as correct."""
    top1 = topk = 0
    for case in cases:
        good = set(accepted[_label(case["gold"]) or ""])
        ranked = [_label(case["prediction"]), *case.get("alternatives", [])]
        top1 += ranked[0] in good
        topk += any(label in good for label in ranked)
    n = len(cases)
    return {
        "n": n,
        "valid": sum(c["prediction"] is not None for c in cases),
        "top1_correct": top1,
        "top1_accuracy": top1 / n if n else 0.0,
        "topk_hits": topk,
        "topk_hit_rate": topk / n if n else 0.0,
        "mean_suggestions": sum(
            1 + len(c.get("alternatives", [])) for c in cases if c["prediction"]
        )
        / max(1, sum(c["prediction"] is not None for c in cases)),
    }


def by_predicted_topic(
    cases: list[dict[str, Any]], accepted: dict[str, list[str]]
) -> dict[str, dict[str, Any]]:
    """For each first topic the model gave: how many times, and how often it was right."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for case in cases:
        label = _label(case["prediction"])
        if label is not None:
            counts[label][0] += 1
            counts[label][1] += label in accepted[_label(case["gold"]) or ""]
    # A topic with no gold counterpart (SIB-200 has no economy texts) can never be right:
    # its precision says nothing about the model, so it is marked as not covered.
    covered = {label for labels in accepted.values() for label in labels}
    return {
        label: {"n": n, "correct": correct, "precision": correct / n, "covered": label in covered}
        for label, (n, correct) in sorted(counts.items())
    }


def summarize_mapped(cases: list[dict[str, Any]], accepted: dict[str, list[str]]) -> dict[str, Any]:
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        by_lang[case["lang"]].append(case)
    result: dict[str, Any] = {}
    for lang, rows in sorted(by_lang.items()):
        topics: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            topics[_label(row["gold"]) or ""].append(row)
        result[lang] = {
            "all": score_mapped(rows, accepted),
            "by_gold_topic": {
                name: score_mapped(group, accepted) for name, group in sorted(topics.items())
            },
            "by_predicted_topic": by_predicted_topic(rows, accepted),
            "mean_seconds": sum(r["seconds"] for r in rows) / len(rows),
        }
    return result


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


def rescore(path: Path) -> int:
    """Recompute the summary of a saved report from its cases (no model calls)."""
    report = json.loads(path.read_text("utf-8"))
    accepted = report.get("gold_map")
    labels = load_project(Path(report["project"])).labels
    cases = report["cases"]
    report["summary"] = (
        summarize(cases, labels) if accepted is None else summarize_mapped(cases, accepted)
    )
    report["rescored_at"] = time.strftime("%Y-%m-%d")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    sys.stdout.write(json.dumps(report["summary"], ensure_ascii=False, indent=2) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    configure_logging("WARNING")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", type=Path, nargs="?")
    parser.add_argument(
        "--rescore", type=Path, metavar="REPORT", help="Recompute a saved report's summary"
    )
    parser.add_argument(
        "--project", type=Path, default=Path("data/examples/corpora/benchmarks/sib200.yaml")
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--max-texts",
        type=int,
        help="Process at most N new texts in this call, then exit with code 3 (run in batches)",
    )
    parser.add_argument(
        "--pause", type=float, default=0.0, help="Seconds to wait between texts (lower CPU load)"
    )
    parser.add_argument(
        "--gold-map", type=Path, help="YAML: gold label -> list of project labels counted correct"
    )
    args = parser.parse_args(argv)
    if args.rescore:
        return rescore(args.rescore)
    if args.cases is None or args.output is None:
        parser.error("cases and --output are required unless --rescore is given")
    config = load_project(args.project)
    if config.task != "classification":
        parser.error(f"{args.project} is not a classification project")
    accepted: dict[str, list[str]] | None = None
    if args.gold_map:
        accepted = yaml.safe_load(args.gold_map.read_text("utf-8"))
        unknown = {label for labels in accepted.values() for label in labels} - set(config.labels)
        if unknown:
            parser.error(f"--gold-map uses labels outside the project: {sorted(unknown)}")
    client = OpenAIChatClient()
    rows = [json.loads(line) for line in args.cases.read_text("utf-8").splitlines() if line]
    if accepted is not None:
        rows = [row for row in rows if row["gold"]["label"] in accepted]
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
            alternatives: list[str] = []
            try:
                suggestion = predict_suggestion(config, row["text"], client)
                prediction: dict[str, Any] | None = suggestion["label"]
                alternatives = suggestion["alternatives"]
            except (ValueError, TypeError, httpx.HTTPError) as exc:
                prediction, error = None, f"{type(exc).__name__}: {exc}"[:300]
            case = {
                "external_id": row.get("external_id"),
                "lang": row.get("lang", "all"),
                "split": row.get("split", "all"),
                "gold": row["gold"],
                "prediction": prediction,
                **({"alternatives": alternatives} if alternatives else {}),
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
        "scoring": (
            "accuracy and macro-F1 over project labels; invalid answer = wrong label"
            if accepted is None
            else "top-1 accuracy and top-k hit rate with --gold-map; invalid answer = miss"
        ),
        **({"gold_map": accepted} if accepted is not None else {}),
        "measured_at": time.strftime("%Y-%m-%d"),
        "summary": (
            summarize(cases, config.labels)
            if accepted is None
            else summarize_mapped(cases, accepted)
        ),
        "cases": cases,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    checkpoint.unlink()
    sys.stdout.write(json.dumps(report["summary"], ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
