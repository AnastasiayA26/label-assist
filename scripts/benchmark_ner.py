"""Measure NER hints of the configured model on a JSONL file with gold spans.

Usage (model server from OPENAI_BASE_URL / OPENAI_MODEL):
    python scripts/benchmark_ner.py data/examples/corpora/benchmarks/wikineural.jsonl \
        --project data/examples/corpora/benchmarks/wikineural.yaml \
        --output data/metrics/wikineural-v2.json

Gentle mode for a laptop: --max-texts 50 --pause 0.5 processes one batch and exits
with code 3; run the same command again to continue from the checkpoint.

Each input line needs "text" and "gold": {"entities": [...]}; "lang" and
"length_bin" are optional groupings. An invalid answer counts as zero predicted
spans, so every gold entity of that text is a miss. The main score is strict:
start, end and type must all match. Three softer views show how close the hints are:
span_any_type (same start and end, any type), overlap_any_type (each gold entity
paired with at most one overlapping prediction, any type) and
edge_punctuation_normalised (strict, after stripping quotes and brackets from the
edges of gold and predicted spans alike).

Recompute the summary of a saved report without calling the model, optionally
against human-checked labels (written to a new file):
    python scripts/benchmark_ner.py --rescore data/metrics/wikineural-v4.json
    python scripts/benchmark_ner.py --rescore data/metrics/wikineural-v4.json \
        --gold data/gold-check/consensus.jsonl --output data/metrics/wikineural-v4-checked.json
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

from annotator.config import label_group, load_project
from annotator.logging_config import configure_logging
from annotator.prelabel import OpenAIChatClient, predict_label

LOG = logging.getLogger("benchmark_ner")


Span = tuple[int, int, str]
# WikiNEuRal sometimes keeps half of a quote pair in a span: «Зенита »».
EDGE_PUNCTUATION = " \t\"'«»“”„()[]"


def spans(label: dict[str, Any] | None, groups: bool = False) -> set[Span]:
    """(start, end, label) triples; with groups, ORG.company becomes ORG."""
    return {
        (e["start"], e["end"], (label_group(e["label"]) or e["label"]) if groups else e["label"])
        for e in (label or {}).get("entities", [])
    }


def _detailed(label: dict[str, Any] | None) -> bool:
    return any(label_group(e["label"]) for e in (label or {}).get("entities", []))


def _prf(tp: int, n_predicted: int, n_gold: int) -> dict[str, float]:
    return {
        "precision": tp / n_predicted if n_predicted else 0.0,
        "recall": tp / n_gold if n_gold else 0.0,
        "f1": 2 * tp / (n_predicted + n_gold) if n_predicted + n_gold else 0.0,
    }


def _overlap_matches(gold: set[Span], predicted: set[Span]) -> int:
    """Pair each gold span with at most one overlapping prediction (any type)."""
    used: set[Span] = set()
    matched = 0
    for g in sorted(gold):
        for p in sorted(predicted - used):
            if p[0] < g[1] and g[0] < p[1]:
                used.add(p)
                matched += 1
                break
    return matched


def _strip_edges(text: str, items: set[Span]) -> set[Span]:
    result = set()
    for start, end, label in items:
        while start < end and text[start] in EDGE_PUNCTUATION:
            start += 1
        while end > start and text[end - 1] in EDGE_PUNCTUATION:
            end -= 1
        result.add((start, end, label))
    return result


def score(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Strict span scores. Detailed GROUP.type predictions are reduced to groups when the
    gold has groups only (WikiNEuRal: PER/ORG/LOC/MISC); gold with detailed types adds
    group_level (both reduced) and type_accuracy (exact type among spans with right edges).
    """
    tp = fp = fn = valid = 0
    span_tp = overlap_tp = normal_tp = n_gold = n_pred = 0
    group_tp = typed_spans = typed_right = 0
    detailed_gold = any(_detailed(case["gold"]) for case in cases)
    has_text = all("text" in case for case in cases)
    for case in cases:
        gold = spans(case["gold"])
        predicted = spans(case["prediction"], groups=not detailed_gold)
        if detailed_gold:
            group_tp += len(spans(case["gold"], True) & spans(case["prediction"], True))
            edges = {p[:2]: p[2] for p in predicted}
            for start, end, label in gold:
                if (start, end) in edges:
                    typed_spans += 1
                    typed_right += edges[(start, end)] == label
        valid += case["prediction"] is not None
        tp += len(gold & predicted)
        fp += len(predicted - gold)
        fn += len(gold - predicted)
        n_gold += len(gold)
        n_pred += len(predicted)
        span_tp += len({g[:2] for g in gold} & {p[:2] for p in predicted})
        overlap_tp += _overlap_matches(gold, predicted)
        if has_text:
            text = case["text"]
            normal_tp += len(_strip_edges(text, gold) & _strip_edges(text, predicted))
    result: dict[str, Any] = {
        "n": len(cases),
        "valid": valid,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        **_prf(tp, tp + fp, tp + fn),
        "span_any_type": _prf(span_tp, n_pred, n_gold),
        "overlap_any_type": _prf(overlap_tp, n_pred, n_gold),
    }
    if has_text:
        result["edge_punctuation_normalised"] = _prf(normal_tp, n_pred, n_gold)
    if detailed_gold:
        result["group_level"] = _prf(group_tp, n_pred, n_gold)
        result["type_accuracy"] = {
            "spans_with_right_edges": typed_spans,
            "exact_type": typed_right,
            "rate": typed_right / typed_spans if typed_spans else 0.0,
        }
    return result


def by_label(cases: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Strict precision, recall and F1 for each label, reduced to groups like score()."""
    detailed_gold = any(_detailed(case["gold"]) for case in cases)
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # gold, predicted, tp
    for case in cases:
        gold = spans(case["gold"])
        predicted = spans(case["prediction"], groups=not detailed_gold)
        for item in gold:
            counts[item[2]][0] += 1
        for item in predicted:
            counts[item[2]][1] += 1
        for item in gold & predicted:
            counts[item[2]][2] += 1
    return {
        label: {"gold": g, "predicted": p, "tp": tp, **_prf(tp, p, g)}
        for label, (g, p, tp) in sorted(counts.items())
    }


def summarize(cases: list[dict[str, Any]]) -> dict[str, Any]:
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        by_lang[case.get("lang", "all")].append(case)
    result: dict[str, Any] = {}
    for lang, rows in sorted(by_lang.items()):
        bins: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            bins[row.get("length_bin", "all")].append(row)
        result[lang] = {
            "all": score(rows),
            "bins": {name: score(group) for name, group in sorted(bins.items())},
            "by_label": by_label(rows),
            "mean_seconds": sum(r["seconds"] for r in rows) / len(rows),
        }
    return result


def _load_gold(path: Path) -> dict[Any, dict[str, Any]]:
    """external_id -> labels from a consensus export ("label") or a JSONL with "gold"."""
    gold = {}
    for line in path.read_text("utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            gold[row["external_id"]] = row.get("label", row.get("gold"))
    return gold


def rescore(path: Path, gold_path: Path | None = None, output: Path | None = None) -> int:
    """Recompute the summary of a saved report; texts come from its input file if missing.

    With gold_path, only texts present there are scored, against those labels, and the
    result goes to output: the original report is never overwritten.
    """
    report = json.loads(path.read_text("utf-8"))
    cases = report["cases"]
    if gold_path is not None:
        checked = _load_gold(gold_path)
        cases = [
            {**c, "gold": checked[c["external_id"]]} for c in cases if c["external_id"] in checked
        ]
        report = {**report, "cases": cases, "gold_source": str(gold_path)}
    source = Path(report.get("input", ""))
    if any("text" not in case for case in cases) and source.is_file():
        texts = {}
        for line in source.read_text("utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                texts[row.get("external_id")] = row["text"]
        for case in cases:
            if case.get("external_id") in texts:
                case.setdefault("text", texts[case["external_id"]])
    report["summary"] = summarize(cases)
    report["rescored_at"] = time.strftime("%Y-%m-%d")
    (output or path).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    sys.stdout.write(json.dumps(report["summary"], ensure_ascii=False, indent=2) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    configure_logging("WARNING")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", type=Path, nargs="?")
    parser.add_argument(
        "--rescore",
        type=Path,
        metavar="REPORT",
        help="Recompute the summary of a saved report (no model calls) and rewrite it",
    )
    parser.add_argument(
        "--gold",
        type=Path,
        help="With --rescore: score against these labels (e.g. a human consensus export)",
    )
    parser.add_argument(
        "--project", type=Path, default=Path("data/examples/corpora/benchmarks/wikineural.yaml")
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, help="Use only the first N texts per language")
    parser.add_argument(
        "--max-texts",
        type=int,
        help="Process at most N new texts in this call, then exit with code 3 (run in batches)",
    )
    parser.add_argument(
        "--pause", type=float, default=0.0, help="Seconds to wait between texts (lower CPU load)"
    )
    args = parser.parse_args(argv)
    if args.gold and not (args.rescore and args.output):
        parser.error("--gold needs --rescore REPORT and --output FILE")
    if args.rescore:
        return rescore(args.rescore, args.gold, args.output)
    if args.cases is None or args.output is None:
        parser.error("cases and --output are required unless --rescore is given")
    config = load_project(args.project)
    client = OpenAIChatClient()
    rows = [json.loads(line) for line in args.cases.read_text("utf-8").splitlines() if line]
    if args.limit:
        counts: dict[str, int] = defaultdict(int)
        kept = []
        for row in rows:
            lang = row.get("lang", "all")
            if counts[lang] < args.limit:
                counts[lang] += 1
                kept.append(row)
        rows = kept
    # Every answer is appended to a checkpoint, so an interrupted run resumes where it stopped.
    checkpoint = args.output.with_suffix(".partial.jsonl")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    done = {}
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
                "length_bin": row.get("length_bin", "all"),
                "text": row["text"],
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
        "scoring": (
            "strict span: start, end and type must match; invalid answer = no spans"
            + ("; detailed types reduced to gold groups" if config.hierarchical else "")
        ),
        "measured_at": time.strftime("%Y-%m-%d"),
        "summary": summarize(cases),
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    checkpoint.unlink()
    sys.stdout.write(json.dumps(report["summary"], ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
