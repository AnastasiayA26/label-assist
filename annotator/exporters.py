"""Explicit consensus export, preserving originals and Unicode character offsets."""

from __future__ import annotations

import csv
import itertools
import json
import logging
import re
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from typing import Any

from .db import Store

LOG = logging.getLogger(__name__)


def tokens_and_tags(
    text: str,
    payload: dict[str, Any],
    boundary_payloads: Iterable[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Unicode word/punctuation tokens split at entity boundaries.

    Pairwise metrics pass both annotations to obtain identical token boundaries.
    CoNLL includes offset comments so exact character spans can be reconstructed.
    """
    all_payloads = [payload, *boundary_payloads]
    boundaries = {
        p
        for annotation in all_payloads
        for entity in annotation["entities"]
        for p in (entity["start"], entity["end"])
    }
    tokens: list[dict[str, Any]] = []
    for match in re.finditer(r"\w+|[^\w\s]", text, flags=re.UNICODE):
        cuts = [
            match.start(),
            *sorted(b for b in boundaries if match.start() < b < match.end()),
            match.end(),
        ]
        for start, end in itertools.pairwise(cuts):
            tag = "O"
            for entity in payload["entities"]:
                if entity["start"] <= start and end <= entity["end"]:
                    tag = ("B-" if start == entity["start"] else "I-") + entity["label"]
                    break
            tokens.append({"text": text[start:end], "start": start, "end": end, "tag": tag})
    return tokens


def export_rows(store: Store, project_id: str, policy: str = "consensus") -> list[dict[str, Any]]:
    config = store.get_project(project_id)
    if policy not in {"consensus", "all"}:
        raise ValueError("Export policy must be consensus or all")
    result: list[dict[str, Any]] = []
    with closing(store.connect()) as conn:
        items = conn.execute(
            "SELECT * FROM item WHERE project_id=? ORDER BY id", (project_id,)
        ).fetchall()
        for item in items:
            annotations = conn.execute(
                "SELECT * FROM annotation WHERE item_id=? ORDER BY source,annotator", (item["id"],)
            ).fetchall()
            adjudication = conn.execute(
                "SELECT * FROM adjudication WHERE item_id=?", (item["id"],)
            ).fetchone()
            base: dict[str, Any] = {
                "item_id": item["id"],
                "external_id": item["external_id"],
                "text": item["text"],
                "task": config.task,
                "condition": item["condition"],
            }
            if policy == "all":
                for a in annotations:
                    result.append(
                        {
                            **base,
                            "label": json.loads(a["label_json"]),
                            "source": a["source"],
                            "annotator": a["annotator"],
                            "created_at": a["created_at"],
                            "duration_seconds": a["duration_seconds"],
                            "hint_shown": bool(a["hint_shown"]),
                            "hint_accepted": None
                            if a["hint_accepted"] is None
                            else bool(a["hint_accepted"]),
                            "model_id": a["model_id"],
                            "prompt_version": a["prompt_version"],
                        }
                    )
                if adjudication:
                    result.append(
                        {
                            **base,
                            "label": json.loads(adjudication["label_json"]),
                            "source": "adjudication",
                            "annotator": adjudication["arbitrator"],
                            "created_at": adjudication["created_at"],
                        }
                    )
            elif adjudication:
                result.append(
                    {
                        **base,
                        "label": json.loads(adjudication["label_json"]),
                        "source": "adjudication",
                        "annotator": adjudication["arbitrator"],
                    }
                )
            else:
                humans = [a for a in annotations if a["source"] == "human"]
                if len(humans) == 2 and humans[0]["label_json"] == humans[1]["label_json"]:
                    result.append(
                        {
                            **base,
                            "label": json.loads(humans[0]["label_json"]),
                            "source": "consensus",
                            "annotator": [a["annotator"] for a in humans],
                        }
                    )
    return result


def export_data(
    store: Store,
    project_id: str,
    path: str | Path,
    format: str = "jsonl",
    policy: str = "consensus",
) -> int:
    config = store.get_project(project_id)
    if format not in {"jsonl", "csv", "parquet", "conll"}:
        raise ValueError("Supported export formats: jsonl, csv, parquet, conll")
    if format == "conll" and config.task != "ner":
        raise ValueError("CoNLL export is available only for NER projects")
    rows = export_rows(store, project_id, policy)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if format == "jsonl":
        with dest.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    elif format in {"csv", "parquet"}:
        # Nested columns serialized identically in both tabular formats.
        flattened = [
            {
                k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                for k, v in row.items()
            }
            for row in rows
        ]
        columns = list(dict.fromkeys(k for row in flattened for k in row)) or [
            "item_id",
            "text",
            "task",
            "label",
            "source",
            "annotator",
        ]
        if format == "csv":
            with dest.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns)
                writer.writeheader()
                writer.writerows(flattened)
        else:
            import pandas as pd

            pd.DataFrame(flattened, columns=columns).to_parquet(dest, index=False)
    else:
        with dest.open("w", encoding="utf-8") as handle:
            for row in rows:
                tokens = tokens_and_tags(row["text"], row["label"])
                metadata = {k: row[k] for k in ("item_id", "source", "annotator", "text")}
                handle.write("# " + json.dumps(metadata, ensure_ascii=False) + "\n")
                handle.write(
                    "# offsets = " + json.dumps([[t["start"], t["end"]] for t in tokens]) + "\n"
                )
                for token in tokens:
                    handle.write(f"{token['text']}\t{token['tag']}\n")
                handle.write("\n")
    LOG.info(
        "Exported dataset",
        extra={
            "event": "export_completed",
            "project_id": project_id,
            "format": format,
            "policy": policy,
            "count": len(rows),
        },
    )
    return len(rows)
