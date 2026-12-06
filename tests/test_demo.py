"""Startup creates empty projects and preserves all existing database contents."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
import yaml

from annotator.config import ProjectConfig
from annotator.db import Store

REPO = Path(__file__).resolve().parents[1]
TABLES = (
    "project",
    "item",
    "annotation",
    "assignment",
    "adjudication",
    "project_label",
    "model_cache",
)


@pytest.fixture
def app_root(tmp_path):
    root = tmp_path / "app"
    (root / "project").mkdir(parents=True)
    (root / "scripts").mkdir()
    shutil.copyfile(REPO / "scripts/bootstrap.py", root / "scripts/bootstrap.py")
    for name, task, labels in (
        ("news", "classification", ["yes", "no"]),
        ("ner", "ner", ["PER", "ORG"]),
    ):
        config = ProjectConfig(
            project_id=f"working-{name}",
            name=name,
            task=task,
            labels=labels,
            instruction="Choose a label",
        )
        (root / "project" / f"{name}.yaml").write_text(yaml.safe_dump(config.model_dump()))
    return root


def run_bootstrap(root, db, skip_demo=None):
    env = {
        **os.environ,
        "LABEL_DB": str(db),
        "PYTHONPATH": str(REPO),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    env.pop("SKIP_DEMO", None)
    if skip_demo is not None:
        env["SKIP_DEMO"] = skip_demo
    result = subprocess.run(
        [sys.executable, str(root / "scripts/bootstrap.py")],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def snapshot(store):
    with closing(store.connect()) as conn:
        return {
            table: [tuple(row) for row in conn.execute(f"SELECT * FROM {table} ORDER BY rowid")]
            for table in TABLES
        }


@pytest.mark.parametrize("skip_demo", [None, "1"])
def test_startup_creates_only_empty_configured_projects_without_bundled_data(
    tmp_path, app_root, skip_demo
):
    db = tmp_path / "fresh.sqlite3"
    assert not (app_root / "data").exists()
    run_bootstrap(app_root, db, skip_demo)
    store = Store(db)
    assert {project["project_id"] for project in store.list_projects()} == {
        "working-news",
        "working-ner",
    }
    before = snapshot(store)
    assert all(not before[table] for table in TABLES if table != "project")
    assert all(not project["demo"] for project in store.list_projects())
    run_bootstrap(app_root, db, skip_demo)
    assert snapshot(store) == before
    assert not (app_root / "data").exists()


def test_startup_preserves_existing_definitions_annotations_and_legacy_demos(tmp_path, app_root):
    db = tmp_path / "existing.sqlite3"
    store = Store(db)
    existing = ProjectConfig(
        project_id="working-news",
        name="Existing project",
        task="classification",
        labels=["old-a", "old-b"],
        instruction="Existing instruction",
        allow_custom_labels=True,
    )
    store.init_project(existing)
    store.add_label(existing.project_id, "Custom label", "reviewer")
    store.import_items(existing.project_id, [{"text": "Existing text", "gold": {"label": "old-a"}}])
    item = store.claim_next(existing.project_id, "anna")
    store.save_model(item["id"], {"label": "old-a"}, "old-model", "old-prompt")
    store.save_annotation(item["id"], "anna", {"label": "old-a"}, 2.0, True)
    store.claim_next(existing.project_id, "boris")
    store.save_annotation(item["id"], "boris", {"label": "old-b"}, 3.0, False)
    store.adjudicate(item["id"], "reviewer", {"label": "old-a"})
    store.import_items(existing.project_id, [{"text": "Pending user text"}])
    store.claim_next(existing.project_id, "anna")
    store.cache_put("existing-cache", {"label": {"label": "old-a"}})
    legacy = existing.model_copy(update={"project_id": "demo-news20", "demo": True})
    store.init_project(legacy)
    store.import_items(legacy.project_id, [{"text": "Existing local demo text"}])
    before = snapshot(store)

    run_bootstrap(app_root, db)
    after = snapshot(store)
    assert set(before["project"]) < set(after["project"])
    assert len(after["project"]) == len(before["project"]) + 1
    assert {project["project_id"] for project in store.list_projects()} == {
        "working-news",
        "working-ner",
        "demo-news20",
    }
    assert {table: rows for table, rows in after.items() if table != "project"} == {
        table: rows for table, rows in before.items() if table != "project"
    }
    run_bootstrap(app_root, db)
    assert snapshot(store) == after
    with closing(store.connect()) as conn:
        assert not conn.execute("PRAGMA foreign_key_check").fetchall()
