"""Recalculate the bilingual benchmark tables from labels and predictions (stdlib only)."""

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path


def _emit(text: str) -> None:
    """Write a command result to stdout; diagnostics go to JSON logs."""
    sys.stdout.write(text + "\n")


METRICS = Path(__file__).resolve().parents[1] / "data" / "metrics"
LANGUAGES = ("en", "ru")
DATASETS = ("sib200", "wikineural")


def read_cases(directory):
    groups = defaultdict(list)
    seen = set()
    with (directory / "benchmark-cases.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            identifier = row["external_id"]
            if identifier in seen:
                raise ValueError(f"Duplicate ID: {identifier}")
            seen.add(identifier)
            if row["dataset"] not in DATASETS or row["lang"] not in LANGUAGES:
                raise ValueError(f"Unexpected dataset or language: {identifier}")
            groups[row["dataset"], row["lang"]].append(row)
    return groups


def score_topics(rows, model, labels):
    gold: Counter[str] = Counter()
    predicted: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    for row in rows:
        answer = row[model]
        truth = row["gold"]
        if truth not in labels or (answer is not None and answer not in labels):
            raise ValueError(f"Unknown topic in {row['external_id']}")
        gold[truth] += 1
        if answer is not None:
            predicted[answer] += 1
            if answer == truth:
                correct[answer] += 1
    category_f1 = []
    for label in labels:
        count = gold[label] + predicted[label]
        category_f1.append(2 * correct[label] / count if count else 0)
    return {
        "n": len(rows),
        "valid": sum(predicted.values()),
        "correct": sum(correct.values()),
        "accuracy": sum(correct.values()) / len(rows),
        "macro_f1": sum(category_f1) / len(labels),
    }


def score_entities(rows, model):
    tp = fp = fn = valid = 0
    for row in rows:
        gold = set(map(tuple, row["gold"]))
        answer = row[model]
        predicted = set(map(tuple, answer or []))
        valid += answer is not None
        tp += len(gold & predicted)
        fp += len(predicted - gold)
        fn += len(gold - predicted)
    denominator = 2 * tp + fp + fn
    return {
        "n": len(rows),
        "valid": valid,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "f1": 2 * tp / denominator if denominator else 0,
    }


def check(actual, expected, dataset, lang, model):
    for metric, value in actual.items():
        if not math.isclose(value, expected[metric], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(
                f"{dataset}/{lang}/{model}: {metric}={value}, report={expected[metric]}"
            )


def main(directory=METRICS):
    groups = read_cases(directory)
    for dataset in DATASETS:
        qwen = json.loads((directory / f"{dataset}.json").read_text(encoding="utf-8"))
        comparison = json.loads(
            (directory / f"{dataset}-baseline.json").read_text(encoding="utf-8")
        )
        for lang in LANGUAGES:
            rows = groups[dataset, lang]
            if not rows:
                raise ValueError(f"No cases for {dataset}/{lang}")
            if dataset == "sib200":
                reference = comparison["languages"][lang]
                for model, report_key in (("qwen", "qwen"), ("baseline", "tfidf")):
                    scores = score_topics(rows, model, qwen["labels"])
                    expected = {"n": reference["n"], **reference[report_key]}
                    check(scores, expected, dataset, lang, report_key)
                    if model == "qwen":
                        check(scores, qwen["languages"][lang], dataset, lang, model)
                    _emit(
                        f"SIB-200 {lang} {report_key}: {scores['correct']}/{scores['n']}, "
                        f"accuracy {scores['accuracy']:.1%}, macro-F1 {scores['macro_f1']:.1%}"
                    )
            else:
                for model in ("qwen", "baseline"):
                    scores = score_entities(rows, model)
                    check(scores, comparison["by_language"][lang][model], dataset, lang, model)
                    if model == "qwen":
                        check(scores, qwen["by_language"][lang]["all"], dataset, lang, model)
                    _emit(
                        f"WikiNEuRal {lang} {model}: {scores['valid']}/{scores['n']} valid, "
                        f"TP/FP/FN {scores['tp']}/{scores['fp']}/{scores['fn']}, "
                        f"micro-F1 {scores['f1']:.2%}"
                    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"Benchmark verification failed: {error}")
