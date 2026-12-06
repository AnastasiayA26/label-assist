"""20 ranked topics, about 100 detailed entity types, and labels added by annotators."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import httpx
import pytest
import respx

import annotator.prelabel as worker
from annotator.cli import main as cli
from annotator.config import ProjectConfig, load_project, validate_label
from annotator.db import Store
from annotator.exporters import export_rows
from annotator.reports import build_report

ROOT = Path(__file__).resolve().parents[1]
CHAT = "http://llm.test/v1/chat/completions"


def chat(content: object) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(content)}}]})


@pytest.fixture
def topics() -> ProjectConfig:
    return load_project(ROOT / "project/news.yaml")


@pytest.fixture
def types() -> ProjectConfig:
    return load_project(ROOT / "project/ner.yaml")


def test_bundled_schemas_have_20_topics_and_about_100_types(topics, types) -> None:
    assert len(topics.labels) == 20 and topics.suggestions == 3
    assert set(topics.label_names) == set(topics.labels)
    assert 95 <= len(types.labels) <= 110
    assert types.groups == ["PER", "ORG", "LOC", "MISC"]
    assert all(f"{group}.other" in types.labels for group in types.groups)
    assert set(types.label_names) == set(types.labels)
    assert topics.allow_custom_labels and types.allow_custom_labels


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"label_names": {"nope": "Нет"}}, "unknown labels"),
        ({"labels": ["PER.x", "ORG"], "group_names": {"PER": "Люди"}}, "GROUP.type"),
        ({"labels": ["PER.x"], "group_names": {"LOC": "Места"}}, "unknown groups"),
        ({"labels": ["PER"], "group_names": {"PER": "Люди"}}, "GROUP.type"),
        ({"suggestions": 3}, "only for classification"),
    ],
)
def test_schema_rules_are_checked(update, message) -> None:
    base = {"project_id": "p", "name": "P", "task": "ner", "labels": ["PER"], "instruction": "x"}
    with pytest.raises(ValueError, match=message):
        ProjectConfig.model_validate({**base, **update})


@pytest.mark.parametrize(
    ("labels", "chosen"),
    [
        (["PER", "ORG.company"], "ORG.company"),
        (["Dr."], "Dr."),
        (["person.name", "org.company"], "person.name"),
    ],
)
def test_legacy_dotted_ner_schema_remains_flat_and_usable(tmp_path, labels, chosen) -> None:
    path = tmp_path / "legacy.sqlite3"
    store = Store(path)
    legacy = {
        "project_id": "legacy",
        "name": "Legacy",
        "task": "ner",
        "labels": labels,
        "instruction": "Choose an entity type",
    }
    original = json.dumps(legacy)
    # Legacy definitions have no hierarchy metadata and accepted arbitrary dotted labels.
    with store.transaction() as conn:
        conn.execute("INSERT INTO project VALUES(?,?,?)", ("legacy", original, "before-upgrade"))
    config = Store(path).get_project("legacy")
    assert not config.hierarchical and config.groups == []
    assert worker.coarse_config(config) is config
    store.import_items("legacy", [{"text": "Acme"}])
    answer = {"entities": [{"start": 0, "end": 4, "label": chosen}]}
    for author in ("anna", "boris"):
        item = store.claim_next("legacy", author)
        store.save_annotation(item["id"], author, answer, 1.0, False)
    assert export_rows(store, "legacy", groups=True)[0]["label"] == answer
    assert "group_level" not in build_report(store, "legacy")
    store.init_project(config)
    with closing(store.connect()) as conn:
        assert conn.execute("SELECT config_json FROM project").fetchone()[0] == original


@pytest.mark.parametrize("grouped", [False, True])
def test_dotted_custom_label_keeps_the_ner_schema_mode(tmp_path, grouped) -> None:
    store = Store(tmp_path / "custom.sqlite3")
    config = ProjectConfig(
        project_id="p",
        name="P",
        task="ner",
        instruction="Choose a type",
        labels=["PER.other", "ORG.other"] if grouped else ["PER", "ORG"],
        allow_custom_labels=True,
    )
    store.init_project(config)
    label = store.add_label("p", "Dr.", "anna", "PER" if grouped else None)
    assert label == ("PER.dr_" if grouped else "dr_")
    restored = store.get_project("p")
    assert restored.hierarchical is grouped
    assert restored.caption(label) == "Dr."
    assert ProjectConfig.model_validate(restored.model_dump()) == restored
    store.import_items("p", [{"text": "Anna"}])
    answer = {"entities": [{"start": 0, "end": 4, "label": label}]}
    for author in ("anna", "boris"):
        item = store.claim_next("p", author)
        store.save_annotation(item["id"], author, answer, 1.0, False)
    exported = export_rows(store, "p", groups=True)[0]["label"]
    assert exported == {"entities": [{"start": 0, "end": 4, "label": "PER" if grouped else "dr_"}]}
    assert ("group_level" in build_report(store, "p")) is grouped


def test_new_label_ids_and_conflicts(topics, types) -> None:
    assert types.new_label("Футбольный  клуб", "ORG") == ("ORG.футбольный_клуб", "Футбольный клуб")
    assert topics.new_label("Crypto") == ("crypto", "Crypto")
    for name, group, message in [
        ("Компания", "ORG", "уже есть"),
        ("company", "ORG", "уже есть"),  # The ID ORG.company exists.
        ("Клуб", None, "группу"),
        ("x", "ORG", "2–60"),
        ("<script>", "ORG", "2–60"),
    ]:
        with pytest.raises(ValueError, match=message):
            types.new_label(name, group)
    with pytest.raises(ValueError, match="уже есть"):
        topics.new_label("спорт")


def test_custom_labels_are_stored_per_project_and_accepted_everywhere(tmp_path, topics) -> None:
    store = Store(tmp_path / "db.sqlite3")
    store.init_project(topics)
    store.import_items(topics.project_id, [{"text": "Биткоин подорожал."}])
    label = store.add_label(topics.project_id, "Криптовалюты", "anna")
    config = store.get_project(topics.project_id)
    assert config.labels[-1] == label == "криптовалюты"
    assert config.caption(label) == "Криптовалюты"
    item = store.claim_next(topics.project_id, "boris")
    store.save_annotation(item["id"], "boris", {"label": label}, 3.0, False)
    assert store.custom_labels(topics.project_id)[0]["created_by"] == "anna"
    with pytest.raises(ValueError, match="уже есть"):
        store.add_label(topics.project_id, "криптовалюты", "boris")
    # The stored definition is unchanged, so re-running init is still allowed.
    store.init_project(topics)
    report = build_report(store, topics.project_id)
    assert report["label_usage"][0] == {
        "label": label, "name": "Криптовалюты", "human": 1, "model": 0,
        "adjudication": 0, "custom": True,
    }  # fmt: skip


def test_projects_without_permission_reject_new_labels(tmp_path, news_config) -> None:
    store = Store(tmp_path / "db.sqlite3")
    store.init_project(news_config)
    with pytest.raises(ValueError, match="нельзя"):
        store.add_label(news_config.project_id, "Погода", "anna")


def test_old_database_gets_the_alternatives_column(tmp_path) -> None:
    path = tmp_path / "old.sqlite3"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(
            "CREATE TABLE annotation (id INTEGER PRIMARY KEY, item_id INTEGER NOT NULL, "
            "annotator TEXT NOT NULL, label_json TEXT NOT NULL, source TEXT NOT NULL, "
            "created_at TEXT NOT NULL, duration_seconds REAL, hint_shown INTEGER NOT NULL DEFAULT 0, "
            "hint_accepted INTEGER, model_id TEXT, prompt_version TEXT, "
            "uncertainty REAL NOT NULL DEFAULT 0, hint_snapshot_json TEXT, "
            "UNIQUE(item_id,annotator,source))"
        )
    Store(path)
    with closing(sqlite3.connect(path)) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(annotation)")}
    assert "alternatives_json" in columns


def test_ranked_labels_keep_known_order_and_accept_a_single_label(topics) -> None:
    assert worker.ranked_labels(topics, {"labels": ["sport", "World", "sport", "health"]}) == [
        "sport",
        "health",
    ]
    assert worker.ranked_labels(topics, {"label": "economy"}) == ["economy"]
    echoed = {"labels": ["science", "weather"], "text": "…", "schema": {}}
    assert worker.ranked_labels(topics, echoed) == ["science", "weather"]
    with pytest.raises(ValueError, match="Expected"):
        worker.ranked_labels(topics, {"topic": "science"})
    with pytest.raises(ValueError, match="None of the labels"):
        worker.ranked_labels(topics, {"labels": ["Sports"]})


def test_one_suggestion_keeps_the_benchmark_prompt(topics) -> None:
    single = topics.model_copy(update={"suggestions": 1})
    messages = worker.build_messages(single, "Текст.")
    assert "Select the single best class." in messages[0]["content"]
    assert json.loads(messages[1]["content"])["schema"]["required"] == ["label"]
    ranked = worker.build_messages(topics, "Текст.")
    assert "Return up to 3 labels" in ranked[0]["content"]
    schema = json.loads(ranked[1]["content"])["schema"]["properties"]["labels"]
    assert schema["maxItems"] == 3 and len(schema["items"]["enum"]) == 20


@respx.mock
def test_ranked_suggestion_is_stored_and_shown_as_a_hint(tmp_path, topics, llm_env) -> None:
    store = Store(tmp_path / "db.sqlite3")
    store.init_project(topics)
    store.import_items(topics.project_id, [{"text": "Банк России снизил ключевую ставку."}])
    respx.post(CHAT).mock(return_value=chat({"labels": ["economy", "business", "economy"]}))
    summary = worker.prelabel(store, topics.project_id)
    assert summary["succeeded"] == 1
    item = store.claim_next(topics.project_id, "anna")
    hint = store.get_hint(item["id"])
    assert hint["label"] == {"label": "economy"} and hint["alternatives"] == ["business"]
    # The human picks the second suggestion: a hit, not an exact acceptance.
    store.save_annotation(item["id"], "anna", {"label": "business"}, 4.0, True)
    report = build_report(store, topics.project_id)
    assert report["suggestion_hits"] == {
        "annotations": 1, "hits": 1, "rate": 1.0,
        "definition": "Share of human labels equal to the model's main or alternative topic",
    }  # fmt: skip
    assert report["hint_acceptance"]["rate"] == 0.0
    rows = export_rows(store, topics.project_id, "all")
    model = next(row for row in rows if row["source"] == "model")
    assert model["alternatives"] == ["business"]
    assert model["label_names"] == {"economy": "Экономика и финансы"}


@respx.mock
def test_two_step_typing_maps_word_forms_and_falls_back_by_group(types, llm_env) -> None:
    text = "Турецкий парламент одобрил присоединение Швеции к НАТО, сказал Эрдоган."
    route = respx.post(CHAT).mock(
        side_effect=[
            chat(
                {
                    "entities": [
                        {"text": "Турецкий парламент", "label": "ORG"},
                        {"text": "Швеции", "label": "LOC"},
                        {"text": "НАТО", "label": "ORG"},
                        {"text": "Эрдоган", "label": "PER"},
                    ]
                }
            ),
            chat(
                {
                    "types": [
                        {"entity": "Турецкий парламент", "type": "ORG.parliament"},
                        {"entity": "Швеция", "type": "LOC.country"},  # Another word form.
                        {"entity": "НАТО", "type": "LOC.country"},  # Wrong group: ignored.
                    ]
                }
            ),
        ]
    )
    client = worker.OpenAIChatClient()
    label = worker.predict_suggestion(types, text, client)["label"]
    assert [(text[e["start"] : e["end"]], e["label"]) for e in label["entities"]] == [
        ("Турецкий парламент", "ORG.parliament"),
        ("Швеции", "LOC.country"),
        ("НАТО", "ORG.other"),
        ("Эрдоган", "PER.other"),
    ]
    first = json.loads(route.calls[0].request.content)["messages"]
    assert json.loads(first[1]["content"])["labels"] == ["PER", "ORG", "LOC", "MISC"]
    second = json.loads(json.loads(route.calls[1].request.content)["messages"][1]["content"])
    allowed = {e["entity"]: e["choose_one_of"] for e in second["entities"]}
    assert all(t.startswith("ORG.") for t in allowed["НАТО"])
    assert validate_label(types, text, label) == label


@respx.mock
def test_unreadable_typing_answer_keeps_names_with_other_types(types, llm_env) -> None:
    respx.post(CHAT).mock(
        side_effect=[
            chat({"entities": [{"text": "Анна", "label": "PER"}]}),
            httpx.Response(200, json={"choices": [{"message": {"content": "не JSON"}}]}),
            httpx.Response(200, json={"choices": [{"message": {"content": "[]"}}]}),
        ]
    )
    label = worker.predict_label(types, "Анна пришла.", worker.OpenAIChatClient())
    assert label == {"entities": [{"start": 0, "end": 4, "label": "PER.other"}]}


@respx.mock
def test_text_without_names_needs_one_request(types, llm_env) -> None:
    route = respx.post(CHAT).mock(return_value=chat({"entities": []}))
    assert worker.predict_label(types, "Идёт дождь.", worker.OpenAIChatClient()) == {"entities": []}
    assert route.call_count == 1


def test_export_can_reduce_detailed_types_to_groups(tmp_path, types) -> None:
    store = Store(tmp_path / "db.sqlite3")
    store.init_project(types)
    text = "Анна работает в Яндексе."
    store.import_items(types.project_id, [{"text": text}])
    answer = {"entities": [
        {"start": 0, "end": 4, "label": "PER.other"},
        {"start": 16, "end": 23, "label": "ORG.company"},
    ]}  # fmt: skip
    for name in ("anna", "boris"):
        item = store.claim_next(types.project_id, name)
        store.save_annotation(item["id"], name, answer, 5.0, False)
    detailed = export_rows(store, types.project_id)[0]
    assert detailed["label_names"] == {"PER.other": "Другой человек", "ORG.company": "Компания"}
    grouped = export_rows(store, types.project_id, groups=True)[0]
    assert [e["label"] for e in grouped["label"]["entities"]] == ["PER", "ORG"]
    assert grouped["label_names"] == {"PER": "Люди", "ORG": "Организации"}


def test_cli_adds_a_label(tmp_path, capsys) -> None:
    db = str(tmp_path / "db.sqlite3")
    assert cli(["--db", db, "init", str(ROOT / "project/ner.yaml")]) == 0
    capsys.readouterr()
    command = ["--db", db, "add-label", "ner-types", "Футбольный клуб", "--group", "ORG"]
    assert cli([*command, "--by", "anna"]) == 0
    assert json.loads(capsys.readouterr().out)["label"] == "ORG.футбольный_клуб"
    assert cli([*command, "--by", "anna"]) == 2  # Already exists.


def test_echoed_schema_with_repeated_keys_does_not_spoil_the_answer(topics) -> None:
    echoed = (
        '{"labels": ["technology", "media_entertainment"], "text": "…", '
        '"schema": {"properties": {"labels": {"type": "string", "type": "array"}}}}'
    )
    assert worker.ranked_labels(topics, worker.parse_json_response(echoed)) == [
        "technology",
        "media_entertainment",
    ]
    for ambiguous in ('{"labels": ["sport"], "labels": ["health"]}',
                      '{"entities": [{"text": "A", "label": "PER", "label": "ORG"}]}'):  # fmt: skip
        with pytest.raises(ValueError, match="Duplicate JSON field"):
            worker.parse_json_response(ambiguous)
