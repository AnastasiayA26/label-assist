#!/usr/bin/env python3
"""Fetch a reproducible, labelled test subset without bundling it in the image.

Examples:
  python scripts/fetch_dataset.py --dataset ag_news --output data/ag_news.jsonl
  python scripts/fetch_dataset.py --dataset wikineural --language ru --limit 50 --output data/wiki_ru.jsonl

The generated gold labels are reference labels; they are never human experiment
results. WikiNEuRal text is reconstructed with one space between source tokens.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _emit(text: str) -> None:
    """Write a command result to stdout; diagnostics go to JSON logs."""
    sys.stdout.write(text + "\n")


DATASETS = {
    "ag_news": "fancyzhx/ag_news",
    "wikineural": "Babelscape/wikineural",
}
LANGUAGES = ("de", "en", "es", "fr", "it", "nl", "pl", "pt", "ru")


def decode_tag(value: Any, tag_names: list[str]) -> str:
    """Decode ClassLabel ids without silently accepting unknown tag values."""
    if isinstance(value, bool):
        raise ValueError("Boolean is not a label ID")  # noqa: TRY004 - public input-validation error
    if isinstance(value, int):
        if not 0 <= value < len(tag_names):
            raise ValueError(f"Label ID {value} is outside dataset features")
        return tag_names[value]
    if isinstance(value, str) and value in tag_names:
        return value
    raise ValueError(f"Unknown dataset tag: {value!r}")


def bio_to_spans(tokens: list[str], tags: list[Any], tag_names: list[str]) -> tuple[str, dict]:
    """Convert strict BIO2 tags to Unicode character spans over joined tokens.

    Orphan I-tags and cross-type I-tags are rejected rather than silently
    rewritten into a different ground truth. The caller records skipped rows.
    """
    if not tokens or len(tokens) != len(tags):
        raise ValueError("tokens and ner_tags must be nonempty and have equal lengths")
    if any(not isinstance(token, str) or not token or token != token.strip() for token in tokens):
        raise ValueError("Tokens must be nonempty strings without surrounding whitespace")
    if not tag_names or len(tag_names) != len(set(tag_names)):
        raise ValueError("Dataset must declare unique BIO tag names")
    for name in tag_names:
        if name != "O" and (len(name) <= 2 or name[:2] not in {"B-", "I-"}):
            raise ValueError(f"Unsupported tag in dataset features: {name}")
    text = " ".join(tokens)
    entities = []
    current = None
    position = 0
    for token, raw_tag in zip(tokens, tags):
        tag = decode_tag(raw_tag, tag_names)
        start, end = position, position + len(token)
        if tag == "O":
            if current is not None:
                entities.append(current)
                current = None
        elif tag.startswith("B-"):
            if current is not None:
                entities.append(current)
            current = {"start": start, "end": end, "label": tag[2:]}
        else:
            if current is None or current["label"] != tag[2:]:
                raise ValueError(f"Invalid BIO2 continuation {tag} at token {token!r}")
            current["end"] = end
        position = end + 1
    if current is not None:
        entities.append(current)
    return text, {"entities": entities}


def class_names(features: Any, column: str, sequence: bool = False) -> list[str]:
    feature = features[column]
    if sequence:
        feature = feature.feature
    names = getattr(feature, "names", None)
    if not names or not all(isinstance(name, str) for name in names):
        raise ValueError(f"Dataset features do not define ClassLabel names for {column}")
    return list(names)


def wikineural_tag_names(readme: str) -> list[str]:
    """Read the published ID mapping when Parquet omits ClassLabel metadata."""
    candidates = re.findall(r"\{[^{}]*['\"]O['\"]\s*:\s*0[^{}]*\}", readme)
    for candidate in candidates:
        try:
            mapping = ast.literal_eval(candidate)
        except (ValueError, SyntaxError):
            continue
        if not isinstance(mapping, dict) or mapping.get("O") != 0:
            continue
        if not all(isinstance(k, str) and type(v) is int for k, v in mapping.items()):
            continue
        if set(mapping.values()) != set(range(len(mapping))):
            continue
        names = [key for key, _ in sorted(mapping.items(), key=lambda entry: entry[1])]
        if all(name == "O" or (name.startswith(("B-", "I-")) and len(name) > 2) for name in names):
            return names
    raise ValueError("Versioned WikiNEuRal card has no valid contiguous BIO label mapping")


def _parquet_for_split(files: list[str], split: str) -> list[str]:
    result = []
    for filename in files:
        path = Path(filename)
        if path.suffix != ".parquet":
            continue
        if path.name.startswith(split + "-") or split in path.parts[:-1]:
            result.append(filename)
    return sorted(result)


def fetch(
    dataset_name: str,
    output: Path,
    limit: int | None = None,
    seed: int = 42,
    language: str = "en",
    revision: str = "main",
) -> dict:
    if dataset_name not in DATASETS:
        raise ValueError("Unknown dataset")
    if language not in LANGUAGES:
        raise ValueError("Unsupported WikiNEuRal language")
    if dataset_name == "ag_news" and language != "en":
        raise ValueError("AG News is English; --language must be en")
    if limit is None:
        limit = 200 if dataset_name == "ag_news" else 50
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("--limit must be a positive integer")
    output = Path(output)
    metadata_path = output.with_suffix(".metadata.json")
    if output == metadata_path:
        raise ValueError("Use a .jsonl output filename")
    if output.exists() or metadata_path.exists():
        raise FileExistsError(f"Refusing to overwrite {output} or {metadata_path}")

    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_download

    repo = DATASETS[dataset_name]
    api = HfApi()
    info = api.dataset_info(repo, revision=revision, timeout=30)
    source_revision = info.sha
    if not source_revision:
        raise RuntimeError("Hugging Face did not return an immutable dataset commit")
    split = "test" if dataset_name == "ag_news" else f"test_{language}"
    artifact_info = info
    files = _parquet_for_split([entry.rfilename for entry in info.siblings or []], split)
    if not files:
        # This official viewer branch is only a compatibility fallback. Record
        # its distinct commit; never pretend converted data has main's SHA.
        artifact_info = api.dataset_info(repo, revision="refs/convert/parquet", timeout=30)
        files = _parquet_for_split(
            [entry.rfilename for entry in artifact_info.siblings or []], split
        )
    if not files or not artifact_info.sha:
        raise RuntimeError(f"No versioned parquet files found for {repo}/{split}")
    paths = [
        hf_hub_download(repo, filename, repo_type="dataset", revision=artifact_info.sha)
        for filename in files
    ]
    dataset = load_dataset("parquet", data_files={split: paths}, split=split)
    label_source = "Parquet ClassLabel feature metadata"
    label_card_sha256 = None
    try:
        names = class_names(
            dataset.features,
            "label" if dataset_name == "ag_news" else "ner_tags",
            sequence=dataset_name == "wikineural",
        )
    except ValueError:
        if dataset_name != "wikineural":
            raise
        # The current official WikiNEuRal Parquet has plain int64 tags and no
        # HF ClassLabel metadata. Its versioned card explicitly publishes IDs.
        card_path = hf_hub_download(
            repo, "README.md", repo_type="dataset", revision=source_revision
        )
        card_text = Path(card_path).read_text(encoding="utf-8")
        names = wikineural_tag_names(card_text)
        label_source = "README.md at source_revision (Parquet has plain integer tags)"
        label_card_sha256 = hashlib.sha256(card_text.encode("utf-8")).hexdigest()
    labels = (
        names if dataset_name == "ag_news" else sorted({name[2:] for name in names if name != "O"})
    )
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    records = []
    selected_indices = []
    seen = set()
    skipped_invalid = []
    duplicates = 0
    for index in indices:
        row = dataset[index]
        try:
            if dataset_name == "ag_news":
                text = row["text"]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("Empty or invalid text")
                gold = {"label": decode_tag(row["label"], names)}
            else:
                text, gold = bio_to_spans(row["tokens"], row["ner_tags"], names)
        except (ValueError, TypeError, KeyError) as exc:
            skipped_invalid.append({"row": index, "reason": str(exc)[:250]})
            continue
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest in seen:
            duplicates += 1
            continue
        seen.add(digest)
        records.append(
            {
                "text": text,
                "gold": gold,
                "external_id": f"{repo}@{artifact_info.sha}:{split}:{index}",
            }
        )
        selected_indices.append(index)
        if len(records) == limit:
            break
    if len(records) != limit:
        raise ValueError(f"Only {len(records)} valid unique rows are available; requested {limit}")

    card_data = info.card_data.to_dict() if info.card_data is not None else {}
    license_value = card_data.get("license", "unknown")
    content = "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in records
    )
    metadata = {
        "dataset": repo,
        "source": f"https://huggingface.co/datasets/{repo}",
        "requested_revision": revision,
        "source_revision": source_revision,
        "artifact_revision": artifact_info.sha,
        "parquet_files": files,
        "split": split,
        "language": language,
        "license": license_value,
        "seed": seed,
        "selection_method": "Python random.Random(seed).shuffle row indices; skip invalid/duplicate text",
        "count": len(records),
        "source_rows": len(dataset),
        "selected_row_indices": selected_indices,
        "labels": labels,
        "source_tag_names": names,
        "label_mapping_source": label_source,
        "label_card_sha256": label_card_sha256,
        "skipped_invalid": skipped_invalid,
        "skipped_duplicates": duplicates,
        "text_conversion": "source text unchanged"
        if dataset_name == "ag_news"
        else "single-space join of source tokens; strict BIO2",
        "annotation_source": "dataset_reference_gold_not_human_experiment",
        "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "downloaded_at": datetime.now(UTC).isoformat(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create protects existing output even when two imports race.
    with metadata_path.open("x", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    try:
        with output.open("x", encoding="utf-8") as handle:
            handle.write(content)
    except Exception:
        metadata_path.unlink()  # Only this invocation's just-created sidecar.
        raise
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--limit", type=int, default=None, help="Default: 200 AG News / 50 WikiNEuRal"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--language", choices=LANGUAGES, default="en")
    parser.add_argument(
        "--revision", default="main", help="HF revision; exact SHA is recorded in metadata"
    )
    args = parser.parse_args()
    try:
        metadata = fetch(
            args.dataset, args.output, args.limit, args.seed, args.language, args.revision
        )
    except Exception as exc:  # noqa: BLE001 - command boundary for provider errors
        parser.exit(1, f"Dataset import failed: {type(exc).__name__}: {exc}\n")
    _emit(
        json.dumps(
            {
                "output": str(args.output),
                "count": metadata["count"],
                "revision": metadata["artifact_revision"],
                "license": metadata["license"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
