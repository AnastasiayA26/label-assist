"""Rebuild the two bilingual UI imports from the same public dataset revisions."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import httpx
import pyarrow.parquet as pq
from fetch_dataset import bio_to_spans


def _emit(text: str) -> None:
    """Write a command result to stdout; diagnostics go to JSON logs."""
    sys.stdout.write(text + "\n")


ROOT = Path(__file__).resolve().parents[1]
CORPORA = ROOT / "data/examples/corpora/benchmarks"
CASES = ROOT / "data/examples/corpora/benchmarks/sources/selection.jsonl"
WORDS = re.compile(r"[^\W_]+(?:[-‐‑’'][^\W_]+)*")
OUTPUT_SHA256 = {
    "sib200": "81b335486cccd05873d32c959c78820364f15d67489e812cad484b721c3ce2a5",
    "wikineural": "c1ed64dabfff4c2540e709e1b939ad64d7aa11e5e738c1341b75200107cde7cb",
}


def download(client, url, expected):
    response = client.get(url)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != expected:
        raise ValueError(f"Source checksum mismatch: {url}")
    return response.content


def sib200(client, manifest, cases):
    revision = manifest["revision"]
    tables = {}
    for path, digest in manifest["source_sha256"].items():
        url = f"https://raw.githubusercontent.com/dadelani/sib-200/{revision}/{path}"
        data = download(client, url, digest)
        language = {"eng_Latn": "en", "rus_Cyrl": "ru"}[Path(path).parent.name]
        reader = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""), delimiter="\t")
        for row in reader:
            tables[language, Path(path).stem, row["index_id"]] = row

    for case in cases:
        external_id = case["external_id"]
        _, split, pair_id, lang = external_id.split(":")
        row = tables[lang, split, pair_id]
        yield {
            "external_id": external_id,
            "pair_id": pair_id,
            "split": split,
            "lang": lang,
            "text": row["text"].strip(),
            "gold": {"label": row["category"]},
            "length_bin": case["length_bin"],
        }


def wikineural(client, manifest, cases):
    tables = {}
    for lang, source in manifest["languages"].items():
        data = download(client, source["source_url"], source["sha256_source"])
        tables[lang] = pq.read_table(io.BytesIO(data), columns=["tokens", "ner_tags"])

    for case in cases:
        external_id = case["external_id"]
        _, split, index = external_id.split(":")
        lang = case["lang"]
        row = tables[lang].slice(int(index), 1).to_pylist()[0]
        text, gold = bio_to_spans(row["tokens"], row["ner_tags"], manifest["tag_names"])
        yield {
            "external_id": external_id,
            "lang": lang,
            "text": text,
            "word_count": len(WORDS.findall(text)),
            "gold": gold,
            "length_bin": case["length_bin"],
            "split": split,
        }


def verify_existing(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"An existing file has different contents: {path}")


def restore(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines()]
    with httpx.Client(follow_redirects=True, timeout=60) as client:
        for dataset, reader in (("sib200", sib200), ("wikineural", wikineural)):
            path = output_dir / f"{dataset}.jsonl"
            expected = OUTPUT_SHA256[dataset]
            if path.exists():
                verify_existing(path, expected)
            else:
                manifest = CORPORA / "sources" / f"{dataset}-manifest.json"
                selection = [case for case in cases if case["dataset"] == dataset]
                rows = reader(client, json.loads(manifest.read_text(encoding="utf-8")), selection)
                data = "".join(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                    for row in rows
                ).encode("utf-8")
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(f"Reconstructed {dataset} differs from the evaluated import")
                # Publish only a complete file and preserve any concurrent import.
                with tempfile.TemporaryDirectory(dir=output_dir) as temporary:
                    complete = Path(temporary) / path.name
                    complete.write_bytes(data)
                    try:
                        os.link(complete, path)
                    except FileExistsError:
                        verify_existing(path, expected)
            _emit(f"{path}: SHA-256 verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=CORPORA)
    try:
        restore(parser.parse_args().output_dir)
    except (OSError, ValueError, httpx.HTTPError) as error:
        parser.exit(1, f"Could not restore the benchmark inputs: {error}\n")
