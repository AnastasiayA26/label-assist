import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from pydantic import ValidationError

from annotator.cli import main
from annotator.config import ProjectConfig, validate_label
from annotator.db import Store
from annotator.exporters import export_data, export_rows, tokens_and_tags
from annotator.reports import build_report, cohen_kappa


@pytest.fixture
def store(tmp_path):
    db = Store(tmp_path / "labels.sqlite3")
    db.init_project(
        ProjectConfig(
            project_id="news",
            name="News",
            task="classification",
            labels=["World", "Sports"],
            instruction="Select a topic",
        )
    )
    return db


def record(text="Football news"):
    return {"text": text, "gold": {"label": "Sports"}}


def submit(store, name, label="Sports", duration=1.0, shown=False):
    item = store.claim_next("news", name)
    assert item
    store.save_annotation(item["id"], name, {"label": label}, duration, shown)
    return item


def test_config_and_payload_validation():
    config = ProjectConfig(
        project_id="ner",
        name="Entities",
        task="ner",
        labels=["PER", "ORG"],
        instruction="Mark people",
    )
    assert (
        validate_label(
            config,
            "Alice Bob",
            {
                "entities": [
                    {"start": 6, "end": 9, "label": "PER"},
                    {"start": 0, "end": 5, "label": "PER"},
                ]
            },
        )["entities"][0]["start"]
        == 0
    )
    for invalid in [
        {"entities": [{"start": 0, "end": 99, "label": "PER"}]},
        {"entities": [{"start": True, "end": 5, "label": "PER"}]},
        {"entities": [{"start": 0, "end": 5, "label": "BAD"}]},
        {"entities": [{"start": 0, "end": 6, "label": "PER"}]},
        {
            "entities": [
                {"start": 0, "end": 5, "label": "PER"},
                {"start": 2, "end": 4, "label": "ORG"},
            ]
        },
        {"entities": [], "extra": 1},
    ]:
        with pytest.raises((ValueError, ValidationError)):
            validate_label(config, "Alice Bob", invalid)
    with pytest.raises(ValidationError):
        ProjectConfig(project_id="../bad", name="X", task="ner", labels=["PER"], instruction="X")


def test_import_atomic_duplicate_and_gold_hidden(store):
    with pytest.raises(ValueError):
        store.import_items("news", [record(), {"text": ""}])
    assert store.stats("news")["items"] == 0
    assert store.import_items("news", [record(), record()]) == 1
    assert store.import_items("news", [record()]) == 0
    item = store.claim_next("news", "alice")
    assert set(item) == {"id", "text", "condition", "assignment_id"}
    assert store.claim_next("news", "alice") == item


def test_concurrent_reservations_exactly_two(store):
    store.import_items("news", [record()])
    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(lambda n: store.claim_next("news", f"person{n}"), range(12)))
    assert sum(r is not None for r in results) == 2
    assert store.stats("news")["pending_assignments"] == 2


def test_owned_assignment_immutable_human_and_release(store):
    store.import_items("news", [record()])
    item = store.claim_next("news", "alice")
    with pytest.raises(ValueError):
        store.save_annotation(item["id"], "bob", {"label": "Sports"}, 1, False)
    store.release_assignment(item["id"], "alice")
    assert store.stats("news")["pending_assignments"] == 0
    submit(store, "alice")
    with pytest.raises(ValueError):
        store.save_annotation(item["id"], "alice", {"label": "World"}, 2, False)
    assert store.claim_next("news", "alice") is None
    store.release_assignment(item["id"], "alice")
    assert store.stats("news")["human_annotations"] == 1


def test_blind_group_and_model_hint_immutable(store):
    store.import_items("news", [record(f"Story {n}") for n in range(4)], experiment=True)
    items = store.pending_model_items("news")
    assert sum(i["condition"] == "without_hint" for i in items) == 2
    for i in items:
        store.save_model(i["id"], {"label": "Sports"}, "qwen@sha", "v1")
        store.save_model(i["id"], {"label": "World"}, "qwen@other", "v2")
        hint = store.get_hint(i["id"])
        if i["condition"] == "without_hint":
            assert hint is None
        else:
            assert hint["label"] == {"label": "Sports"}
    for _ in items:
        item = store.claim_next("news", "alice")
        if item["condition"] == "without_hint":
            with pytest.raises(ValueError):
                store.save_annotation(item["id"], "alice", {"label": "Sports"}, 1, True)
        store.save_annotation(
            item["id"], "alice", {"label": "Sports"}, 1, item["condition"] == "with_hint"
        )
    report = build_report(store, "news")
    assert report["hint_acceptance"] == {
        "shown": 2,
        "accepted": 2,
        "rate": 1.0,
        "definition": "Exact equality to the immutable model hint among human annotations that displayed it",
    }
    assert report["human_model"]["pooled"]["items"] == 4


def test_disagreements_consensus_and_adjudication(store, tmp_path):
    store.import_items("news", [record()])
    item = submit(store, "alice", "Sports")
    assert export_rows(store, "news") == []
    submit(store, "bob", "World")
    assert len(store.disagreements("news")) == 1
    assert export_rows(store, "news") == []
    store.adjudicate(item["id"], "teacher", {"label": "Sports"})
    assert store.disagreements("news") == []
    assert len(export_rows(store, "news", "all")) == 3
    assert export_rows(store, "news")[0]["source"] == "adjudication"
    with pytest.raises(ValueError):
        store.adjudicate(item["id"], "teacher", {"label": "World"})
    assert export_data(store, "news", tmp_path / "out.jsonl") == 1
    assert json.loads((tmp_path / "out.jsonl").read_text())["label"] == {"label": "Sports"}
    assert export_data(store, "news", tmp_path / "out.csv", "csv") == 1
    with pytest.raises(ValueError):
        export_data(store, "news", tmp_path / "out.conll", "conll")


def test_report_known_kappa_and_no_nan(store):
    assert cohen_kappa(["A", "A", "B", "B"], ["A", "B", "B", "B"])["kappa"] == pytest.approx(0.5)
    assert cohen_kappa(["A"], ["A"])["kappa"] is None
    assert cohen_kappa([], [])["kappa"] is None
    json.dumps(build_report(store, "news"), allow_nan=False)
    store.import_items("news", [record(f"Story {n}") for n in range(4)], experiment=True)
    for name, labels in [
        ("alice", ["World", "World", "Sports", "Sports"]),
        ("bob", ["World", "Sports", "Sports", "Sports"]),
    ]:
        for label in labels:
            submit(store, name, label, duration=2)
    report = build_report(store, "news")
    assert report["human_human"]["pooled"]["kappa"] == pytest.approx(0.5)
    assert report["stats"]["completed_items"] == 4
    assert report["speed"]["by_condition"]["with_hint"]["mean_seconds"] == 2
    assert not report["experiment"]["complete"]
    json.dumps(report, allow_nan=False)


def test_missing_demo_timings_keep_all_annotations_in_report(store):
    demo = store.get_project("news").model_copy(update={"project_id": "timing-demo", "demo": True})
    store.init_project(demo)
    store.import_items(demo.project_id, [record("First item"), record("Second item")])
    for name, durations in [("alice", [0.0, 4.0]), ("bob", [None, None])]:
        for duration in durations:
            item = store.claim_next(demo.project_id, name)
            store.save_annotation(item["id"], name, {"label": "Sports"}, duration, False)

    report = build_report(store, demo.project_id)
    assert report["stats"]["human_annotations"] == 4
    assert report["human_human"]["pooled"]["items"] == 2
    assert report["speed"]["by_condition"]["with_hint"] == {
        "annotations": 4,
        "timed_annotations": 2,
        "mean_seconds": 2.0,
        "median_seconds": 2.0,
        "total_seconds": 4.0,
    }
    bob = next(r for r in report["speed"]["by_annotator"] if r["annotator"] == "bob")
    assert bob["annotations"] == 2 and bob["timed_annotations"] == 0
    assert bob["mean_seconds"] is bob["median_seconds"] is bob["total_seconds"] is None


def test_ner_unicode_tokens_exact_span_and_export(tmp_path):
    store = Store(tmp_path / "ner.db")
    config = ProjectConfig(
        project_id="ner",
        name="Entities",
        task="ner",
        labels=["PER", "LOC"],
        instruction="Mark names",
    )
    store.init_project(config)
    text = "Анна в Москве."
    label = {
        "entities": [
            {"start": 0, "end": 4, "label": "PER"},
            {"start": 7, "end": 13, "label": "LOC"},
        ]
    }
    store.import_items("ner", [{"text": text, "gold": label}])
    for name in ["alice", "bob"]:
        item = store.claim_next("ner", name)
        store.save_annotation(item["id"], name, label, 1, False)
    report = build_report(store, "ner")
    assert report["human_human"]["pooled"]["span_f1"] == 1
    assert report["human_human"]["pooled"]["token_bio"]["kappa"] == 1
    assert export_data(store, "ner", tmp_path / "ner.conll", "conll") == 1
    output = (tmp_path / "ner.conll").read_text()
    assert "Анна\tB-PER" in output and "Москве\tB-LOC" in output
    partial = {"entities": [{"start": 0, "end": 3, "label": "PER"}]}
    a = tokens_and_tags(text, label, [partial])
    b = tokens_and_tags(text, partial, [label])
    assert [(t["start"], t["end"]) for t in a] == [(t["start"], t["end"]) for t in b]
    assert a[1]["tag"] == "I-PER" and b[1]["tag"] == "O"


def test_input_guards_and_cache(store):
    store.import_items("news", [record()])
    config = store.get_project("news")
    with pytest.raises(ValueError):
        store.init_project(config.model_copy(update={"prompt_version": "v2"}))
    for name in ["", "model", "arbitrator", "  "]:
        with pytest.raises(ValueError):
            store.claim_next("news", name)
    item = store.claim_next("news", "alice")
    for duration in [None, -1, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            store.save_annotation(item["id"], "alice", {"label": "Sports"}, duration, False)
    with pytest.raises(ValueError):
        store.save_annotation(item["id"], "alice", {"label": "Sports"}, 1, True)
    store.cache_put("cache", {"label": "Sports"})
    assert store.cache_get("cache") == {"label": "Sports"}
    assert store.cache_get("missing") is None


def test_cli_round_trip(tmp_path, capsys):
    config = tmp_path / "news.yaml"
    config.write_text(
        "project_id: news\nname: News\ntask: classification\nlabels: [World, Sports]\ninstruction: Choose topic\n"
    )
    db = str(tmp_path / "cli.db")
    assert main(["--db", db, "init", str(config)]) == 0
    source = tmp_path / "items.jsonl"
    source.write_text(json.dumps(record()) + "\n")
    assert main(["--db", db, "import", "news", str(source)]) == 0
    assert main(["--db", db, "report", "news", "--output", str(tmp_path / "report.json")]) == 0
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["stats"]["items"] == 1
    assert report["human_human"]["pooled"]["kappa"] is None


def test_parquet_round_trip(store, tmp_path):
    import pandas as pd

    store.import_items("news", [record()])
    submit(store, "alice")
    submit(store, "bob")
    output = tmp_path / "out.parquet"
    assert export_data(store, "news", output, "parquet") == 1
    data = pd.read_parquet(output)
    assert data.iloc[0]["text"] == "Football news"
    assert json.loads(data.iloc[0]["label"]) == {"label": "Sports"}


def test_full_annotation_without_hints_is_not_completed_experiment(store):
    store.import_items(
        "news", [record(f"Experiment story {n}") for n in range(200)], experiment=True
    )
    for name in ("alice", "bob"):
        for _ in range(200):
            submit(store, name, shown=False)
    report = build_report(store, "news")
    experiment = report["experiment"]
    assert experiment["groups"]["with_hint"]["completed_items"] == 100
    assert experiment["groups"]["without_hint"]["completed_items"] == 100
    assert experiment["annotation_complete"] is True
    assert experiment["hint_exposure_valid"] is False
    assert experiment["with_hint_annotations_without_hint"] == 200
    assert experiment["without_hint_annotations_with_hint"] == 0
    assert experiment["complete"] is False
    assert any("without a shown hint" in warning for warning in report["warnings"])


def test_legacy_project_json_loads_with_transformers_defaults(store):
    legacy = store.get_project("news").model_dump()
    for field in ("model_backend", "model_file", "model_context", "demo"):
        legacy.pop(field)
    with store.transaction() as connection:
        connection.execute(
            "UPDATE project SET config_json=? WHERE project_id=?", (json.dumps(legacy), "news")
        )
    restored = store.get_project("news")
    assert restored.model_backend == "transformers"
    assert restored.model_file is None
    assert restored.model_context == 4096
    assert restored.demo is False
    store.import_items("news", [record()])
    submit(store, "alice")
    assert store.stats("news")["human_annotations"] == 1


def test_llama_cpp_project_requires_safe_repo_filename(store):
    base = store.get_project("news").model_dump()
    base["model_backend"] = "llama_cpp"
    with pytest.raises(ValidationError, match="model_file is required"):
        ProjectConfig.model_validate(base)
    config = ProjectConfig.model_validate(
        {**base, "model_file": "qwen2.5-1.5b-instruct-q4_k_m.gguf"}
    )
    assert config.model_backend == "llama_cpp"
    assert (
        ProjectConfig.model_validate({**base, "model_file": "quantized/model.gguf"}).model_file
        == "quantized/model.gguf"
    )
    for invalid in (
        "",
        " ",
        "/tmp/model.gguf",
        "../model.gguf",
        "sub/../../model.gguf",
        r"C:\model.gguf",
        r"..\model.gguf",
        r"sub\..\model.gguf",
        r"\\server\share\model.gguf",
        "C:model.gguf",
        ".",
        "./",
    ):
        with pytest.raises(ValidationError):
            ProjectConfig.model_validate({**base, "model_file": invalid})
    with pytest.raises(ValidationError):
        ProjectConfig.model_validate(
            {**base, "model_backend": "unknown", "model_file": "model.gguf"}
        )


def test_model_context_is_bounded(store):
    base = store.get_project("news").model_dump()
    for context in (512, 4096, 8192):
        assert (
            ProjectConfig.model_validate({**base, "model_context": context}).model_context
            == context
        )
    for context in (0, 511, 8193):
        with pytest.raises(ValidationError):
            ProjectConfig.model_validate({**base, "model_context": context})


def test_reinitializing_legacy_config_preserves_existing_annotations(store):
    store.import_items("news", [record()])
    submit(store, "alice")
    current = store.get_project("news")
    legacy = current.model_dump()
    for field in ("model_backend", "model_file", "model_context", "demo"):
        legacy.pop(field)
    with store.transaction() as connection:
        connection.execute(
            "UPDATE project SET config_json=? WHERE project_id=?", (json.dumps(legacy), "news")
        )
        before = [tuple(row) for row in connection.execute("SELECT * FROM annotation ORDER BY id")]
    store.init_project(current)
    with store.transaction() as connection:
        after = [tuple(row) for row in connection.execute("SELECT * FROM annotation ORDER BY id")]
    assert after == before
    assert store.get_project("news") == current
    assert store.stats("news")["human_annotations"] == 1
    assert build_report(store, "news")["demo"] is False
    with pytest.raises(ValueError, match="already contains data"):
        store.init_project(current.model_copy(update={"labels": ["World", "Sports", "Business"]}))


def test_http_project_definition_ignores_retired_inference_settings(store):
    current = store.get_project("news")
    store.import_items("news", [record()])
    legacy = current.model_dump()
    legacy.update(
        model_id="old-weights",
        model_revision="old-revision",
        model_backend="llama_cpp",
        model_file="old.gguf",
        model_context=1024,
    )
    with store.transaction() as connection:
        connection.execute(
            "UPDATE project SET config_json=? WHERE project_id=?", (json.dumps(legacy), "news")
        )
    store.init_project(current)
    restored = store.get_project("news")
    assert restored.model_file == "old.gguf"
    assert restored.definition() == current.definition()
    assert (
        not {"model_id", "model_revision", "model_backend", "model_context", "model_file"}
        & restored.definition().keys()
    )
