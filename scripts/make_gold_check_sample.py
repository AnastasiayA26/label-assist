"""Pick a small WikiNEuRal subset for a blind human check of the automatic gold labels.

Usage (after scripts/restore_benchmark_inputs.py):
    python scripts/make_gold_check_sample.py
    label init data/examples/corpora/benchmarks/wikineural-check.yaml
    label import benchmark-wikineural-check data/gold-check/wikineural-check.jsonl

Takes the same number of texts from every length group of every language
(default 25 x 4 groups x 2 languages = 200), with a fixed seed. The original
WikiNEuRal labels stay in "gold": the app hides them from annotators and later
compares them with the human consensus. Texts are written to data/gold-check/,
which Git ignores.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data/examples/corpora/benchmarks/wikineural.jsonl"
DEFAULT_OUTPUT = ROOT / "data/gold-check/wikineural-check.jsonl"


def pick(rows: list[dict[str, Any]], per_group: int, seed: int) -> list[dict[str, Any]]:
    """Stratified sample: per_group texts for each (language, length group), stable order."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row.get("lang", "all"), row.get("length_bin", "all")].append(row)
    rng = random.Random(seed)
    chosen: list[dict[str, Any]] = []
    for key in sorted(groups):
        members = sorted(groups[key], key=lambda r: str(r["external_id"]))
        if len(members) < per_group:
            raise ValueError(f"Group {key} has only {len(members)} texts, need {per_group}")
        chosen.extend(rng.sample(members, per_group))
    return chosen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--per-group", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if not args.input.exists():
        parser.error(f"{args.input} not found: run scripts/restore_benchmark_inputs.py first")
    rows = [json.loads(line) for line in args.input.read_text("utf-8").splitlines() if line]
    chosen = pick(rows, args.per_group, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ("external_id", "lang", "length_bin", "text", "gold")
    args.output.write_text(
        "".join(
            json.dumps({k: row[k] for k in fields if k in row}, ensure_ascii=False) + "\n"
            for row in chosen
        ),
        encoding="utf-8",
    )
    sys.stdout.write(f"{args.output}: {len(chosen)} texts\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
