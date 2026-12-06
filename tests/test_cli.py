"""CLI error handling emits machine-readable diagnostics."""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_corrupt_database_emits_structured_cli_error(tmp_path):
    database = tmp_path / "corrupt.sqlite3"
    database.write_bytes(b"not a SQLite database")
    result = subprocess.run(
        [sys.executable, "-m", "annotator.cli", "--db", str(database), "report", "news"],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "LOG_LEVEL": "INFO"},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    messages = [json.loads(line) for line in result.stderr.splitlines()]
    assert len(messages) == 1
    error = messages[0]
    assert error["level"] == "ERROR"
    assert error["event"] == "cli_error"
    assert error["command"] == "report"
    assert "not a database" in error["error"]
