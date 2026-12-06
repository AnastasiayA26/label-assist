"""Synthetic demonstration fixtures are isolated from actual human experiments."""

import json
from contextlib import closing
from pathlib import Path

import pytest

from annotator.config import ProjectConfig
from annotator.db import Store
from annotator.exporters import export_data, export_rows
from annotator.reports import build_report
from scripts.bootstrap import seed_news20
from scripts.demo_annotations import ANNOTATORS, FIXTURE_MODEL, seed_demo


def snapshot(store, project_id):
    with closing(store.connect()) as connection:
        return {
            "project": [
                tuple(row)
                for row in connection.execute(
                    "SELECT * FROM project WHERE project_id=?", (project_id,)
                )
            ],
            "items": [
                tuple(row)
                for row in connection.execute(
                    "SELECT * FROM item WHERE project_id=? ORDER BY id", (project_id,)
                )
            ],
            "annotations": [
                tuple(row)
                for row in connection.execute(
                    "SELECT a.* FROM annotation a JOIN item i ON i.id=a.item_id WHERE i.project_id=? ORDER BY a.id",
                    (project_id,),
                )
            ],
            "assignments": [
                tuple(row)
                for row in connection.execute(
                    "SELECT a.* FROM assignment a JOIN item i ON i.id=a.item_id WHERE i.project_id=? ORDER BY a.id",
                    (project_id,),
                )
            ],
            "adjudications": [
                tuple(row)
                for row in connection.execute(
                    "SELECT a.* FROM adjudication a JOIN item i ON i.id=a.item_id WHERE i.project_id=? ORDER BY a.item_id",
                    (project_id,),
                )
            ],
        }


def test_news_sample_remaps_item_ids_and_preserves_a_presenters_decision(tmp_path):
    store = Store(tmp_path / "demo.sqlite3")
    seed_demo(store)
    previous = snapshot(store, "demo-classification")
    path = Path(__file__).resolve().parents[1] / "data/examples/news20/news20.sqlite3"
    project = "demo-news20"

    assert seed_news20(store, path)
    stats = store.stats(project)
    assert (stats["items"], stats["human_annotations"], stats["model_annotations"]) == (20, 40, 20)
    unresolved = store.disagreements(project)
    assert unresolved
    case = unresolved[0]
    original_count = len(export_rows(store, project))
    store.adjudicate(case["id"], "presenter", case["annotations"][0]["label"])
    assert not seed_news20(store, path)
    assert len(export_rows(store, project)) == original_count + 1
    assert snapshot(store, "demo-classification") == previous
    with closing(store.connect()) as conn:
        assert not conn.execute("PRAGMA foreign_key_check").fetchall()


def test_demo_is_idempotent_and_never_changes_real_project(tmp_path):
    store = Store(tmp_path / "data.sqlite3")
    store.init_project(
        ProjectConfig(
            project_id="news-experiment",
            name="Real experiment",
            task="classification",
            labels=["yes", "no"],
            instruction="Select a label",
        )
    )
    store.import_items(
        "news-experiment", [{"text": "Real untouched experiment item"}], experiment=True
    )
    real_item = store.claim_next("news-experiment", "actual-person")
    store.save_annotation(real_item["id"], "actual-person", {"label": "yes"}, 8.5, False)
    original = snapshot(store, "news-experiment")
    result = seed_demo(store)
    assert result["annotation_source"] == "synthetic_test_fixtures_not_human_experiment"
    assert set(result["projects"]) == {"demo-classification", "demo-ner"}
    before = {name: snapshot(store, name) for name in result["projects"]}
    repeated = seed_demo(store)
    assert all(project["imported"] == 0 for project in repeated["projects"].values())
    assert snapshot(store, "news-experiment") == original
    assert {name: snapshot(store, name) for name in before} == before
    for project_id in before:
        config = store.get_project(project_id)
        assert config.demo is True
        assert "тестовые ответы" in config.name
        rows = export_rows(store, project_id, policy="all")
        assert all(row["model_id"] == FIXTURE_MODEL for row in rows if row["source"] == "model")
        assert all(row["annotator"] in ANNOTATORS for row in rows if row["source"] == "human")


def test_demo_metrics_consensus_disagreement_and_exports(tmp_path):
    store = Store(tmp_path / "data.sqlite3")
    seed_demo(store)
    report = build_report(store, "demo-classification")
    assert report["demo"] is True
    assert any(
        "synthetic test fixtures" in warning and "not a real human experiment" in warning
        for warning in report["warnings"]
    )
    assert report["stats"]["items"] == 4
    assert report["stats"]["human_annotations"] == 8
    assert report["stats"]["model_annotations"] == 4
    assert report["stats"]["adjudicated_items"] == 1
    assert report["human_human"]["pooled"]["kappa"] == pytest.approx(0.2)
    assert report["hint_acceptance"]["rate"] == pytest.approx(0.5)
    assert report["experiment"]["complete"] is False
    assert len(store.disagreements("demo-classification")) == 1
    assert export_data(store, "demo-classification", tmp_path / "demo.jsonl") == 3
    rows = [json.loads(line) for line in (tmp_path / "demo.jsonl").read_text().splitlines()]
    assert len([r for r in rows if r["source"] == "adjudication"]) == 1
    assert len(store.disagreements("demo-ner")) == 1
    assert export_data(store, "demo-ner", tmp_path / "demo.conll", format="conll") == 2
    assert "Иван\tB-PER" in (tmp_path / "demo.conll").read_text()
    assert build_report(store, "demo-ner")["human_human"]["pooled"]["span_f1"] is not None


def test_demo_does_not_label_user_added_texts(tmp_path):
    store = Store(tmp_path / "data.sqlite3")
    seed_demo(store)
    store.import_items(
        "demo-classification", [{"text": "User-added text must not receive fixture labels"}]
    )
    seed_demo(store)
    remaining = store.pending_model_items("demo-classification")
    assert len(remaining) == 1
    assert remaining[0]["text"] == "User-added text must not receive fixture labels"
    with closing(store.connect()) as connection:
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM annotation WHERE item_id=?", (remaining[0]["id"],)
            ).fetchone()[0]
            == 0
        )
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM assignment WHERE item_id=?", (remaining[0]["id"],)
            ).fetchone()[0]
            == 0
        )
