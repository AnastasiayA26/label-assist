"""UTF-8 CSV and JSONL input shared by the CLI and the Streamlit upload form."""

import csv
import json
from pathlib import Path
from typing import Any, TextIO


def parse_records(stream: TextIO, filename: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if Path(filename).suffix.lower() == ".csv":
        reader = csv.DictReader(stream)
        try:
            if reader.fieldnames and "text" not in reader.fieldnames:
                raise ValueError("В CSV нужна колонка text.")
            for row in reader:
                record: dict[str, Any] = dict(row)
                gold = record.pop("gold", None)
                if gold:
                    try:
                        record["gold"] = json.loads(gold)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"Строка {reader.line_num}: gold должен содержать JSON."
                        ) from exc
                records.append(record)
        except csv.Error as exc:
            raise ValueError(f"Строка {reader.line_num}: некорректный CSV.") from exc
    else:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Строка {number}: некорректный JSON.") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Строка {number}: ожидается JSON-объект.")  # noqa: TRY004 - public input-validation error
            records.append(record)
    return records


def read_records(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    with source.open(encoding="utf-8-sig", newline="") as handle:
        return parse_records(handle, source.name)
