from concurrent.futures import ThreadPoolExecutor

import pytest

from annotator.config import ProjectConfig
from annotator.db import Store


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


def test_disagreements_consensus_and_adjudication(store):
    store.import_items("news", [record()])
    item = submit(store, "alice", "Sports")
    submit(store, "bob", "World")
    assert len(store.disagreements("news")) == 1
    store.adjudicate(item["id"], "teacher", {"label": "Sports"})
    assert store.disagreements("news") == []
    with pytest.raises(ValueError):
        store.adjudicate(item["id"], "teacher", {"label": "World"})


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
