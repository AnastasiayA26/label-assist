"""UI regression checks with a real temporary SQLite database; no model downloads."""

import json
import logging
from contextlib import closing
from pathlib import Path

import httpx
import pandas as pd
import pytest
import streamlit as st
from annotated_text.util import get_annotated_html
from streamlit.testing.v1 import AppTest

from annotator.cli import read_records
from annotator.config import ProjectConfig
from annotator.db import Store
from ui.app import (
    FRAGMENT,
    MAX_UPLOAD_BYTES,
    OCCURRENCE,
    TASK_CLASSIFICATION,
    TASK_NER,
    TYPE,
    annotator_name,
    demo_text_from_file,
    editor_payload,
    entities_to_rows,
    fragment_occurrences,
    parse_import,
    plural,
    preview_parts,
    timer_elapsed,
    timer_pause,
    timer_resume,
)

APP = Path(__file__).resolve().parents[1] / "ui" / "app.py"


def test_import_reads_jsonl_and_csv_gold_without_eval():
    assert parse_import(b'{"text":"hello"}\n', "items.jsonl") == [{"text": "hello"}]
    rows = parse_import(b'text,gold\nhello,"{""label"":""yes""}"\n', "items.csv")
    assert rows == [{"text": "hello", "gold": {"label": "yes"}}]
    with pytest.raises(ValueError, match="text"):
        parse_import(b'{"label":"yes"}', "items.jsonl")
    with pytest.raises(ValueError, match="JSON"):
        parse_import(b'text,gold\nhello,__import__("os")', "items.csv")


def test_timer_excludes_pause_and_retains_time_across_reruns():
    timer = {"elapsed": 0.0, "since": 10.0, "running": True}
    assert timer_elapsed(timer, 13.0) == 3.0
    timer_pause(timer, 15.0)
    assert timer_elapsed(timer, 100.0) == 5.0
    timer_resume(timer, 100.0)
    assert timer_elapsed(timer, 102.0) == 7.0


def test_csv_import_preserves_ids_for_ui_and_cli(tmp_path):
    source = tmp_path / "texts.csv"
    source.write_bytes('id,text,gold\r\nrow-1,"две\nстроки",\r\n'.encode("utf-8-sig"))
    expected = [{"id": "row-1", "text": "две\nстроки"}]
    assert read_records(source) == expected
    assert parse_import(source.read_bytes(), source.name) == expected


def rows(*values):
    return pd.DataFrame(
        [{FRAGMENT: f, TYPE: t, OCCURRENCE: n} for f, t, n in values],
        columns=[FRAGMENT, TYPE, OCCURRENCE],
    )


@pytest.mark.parametrize(
    ("text", "table", "expected"),
    [
        ("Анна живёт в Туле.", rows(("Анна", "PER", 1), ("Туле", "LOC", None)), [(0, 4), (13, 17)]),
        ("Anna met Anna.", rows(("Anna", "PER", 2.0)), [(9, 13)]),
        ("Alice joined Google.", rows((" Google ", "ORG", 1)), [(13, 19)]),
        ("Nothing here.", rows(), []),
        ("Nothing here.", rows((None, None, None)), []),
    ],
    ids=["ru-default-occurrence", "en-second-mention", "en-trims-spaces", "empty", "blank-row"],
)
def test_ner_editor_turns_fragments_into_offsets(text, table, expected):
    payload = editor_payload(table, text)
    assert [(e["start"], e["end"]) for e in payload["entities"]] == expected


@pytest.mark.parametrize(
    ("table", "message"),
    [
        (rows(("Анна", None, 1)), "заполните"),
        (rows(("Мария", "PER", 1)), "не найден"),
        (rows(("Анна", "PER", 3)), "встречается в тексте 2"),
        (rows(("Анна", "PER", 1.5)), "целым"),
        (rows(("Анна Петрова", "PER", 1), ("Петрова", "PER", 1)), "пересекаются"),
    ],
    ids=["no-type", "missing", "too-few", "fraction", "overlap"],
)
def test_ner_editor_explains_errors_in_russian(table, message):
    with pytest.raises(ValueError, match=message):
        editor_payload(table, "Анна Петрова и Анна.")


@pytest.mark.parametrize(
    "text",
    ["Anna met Anna Lee in Paris.", "Анна встретила Анну Ли в Париже. Анна ушла."],
    ids=["en", "ru"],
)
def test_ner_editor_round_trips_stored_spans(text):
    entities = []
    for fragment, label in [("Anna", "PER"), ("Paris", "LOC"), ("Анна", "PER"), ("Париже", "LOC")]:
        for start in fragment_occurrences(text, fragment):
            entities.append({"start": start, "end": start + len(fragment), "label": label})
    entities.sort(key=lambda e: e["start"])
    shown = pd.DataFrame(entities_to_rows(text, entities))
    assert editor_payload(shown, text) == {"entities": entities}


def test_ner_preview_escapes_html_and_preserves_outside_text():
    config = ProjectConfig(
        project_id="p", name="P", task="ner", labels=["ORG"], instruction="Find organisations."
    )
    parts = preview_parts("<b>A&B</b>", [{"start": 3, "end": 6, "label": "ORG"}], config)
    rendered = get_annotated_html(*parts)
    assert "&lt;b&gt;" in rendered and "&lt;/b&gt;" in rendered
    assert "A&amp;B" in rendered
    assert "color:#17212b" in rendered.replace(" ", "")


@pytest.fixture
def configured_db(tmp_path, monkeypatch):
    path = tmp_path / "annotations.sqlite3"
    monkeypatch.setenv("LABEL_DB", str(path))
    store = Store(path)
    config = ProjectConfig(
        project_id="ui-demo",
        name="UI demo",
        task="classification",
        labels=["yes", "no"],
        instruction="Choose the class.",
    )
    store.init_project(config)
    return store, config


def button(at, label):
    return next(element for element in at.button if element.label == label)


def select_page(at, page):
    at.sidebar.radio(key="page").set_value(page).run()
    assert not at.exception


def open_project(at, task, project_id):
    at.radio(key="task_selector").set_value(task).run()
    at.selectbox(key="project_selector").set_value(project_id).run()
    assert not at.exception


def login(at, username):
    select_page(at, "Разметка")
    next(
        element for element in at.main.text_input if element.label == "Ваше имя (логин)"
    ).set_value(username)
    button(at, "Начать работу").click().run()
    assert not at.exception


def test_empty_database_has_project_setup_without_exception(tmp_path, monkeypatch):
    monkeypatch.setenv("LABEL_DB", str(tmp_path / "empty.sqlite3"))
    at = AppTest.from_file(str(APP), default_timeout=20).run()
    assert not at.exception
    # The demo needs no database, so a fresh install opens it first.
    assert at.sidebar.radio(key="page").value == "Быстрое демо"
    select_page(at, "Проекты и данные")
    assert any("Проекты и исходные данные" in element.value for element in at.subheader)


def test_classification_save_advances_and_does_not_reuse_label(configured_db):
    store, config = configured_db
    store.import_items(config.project_id, [{"text": "first example"}, {"text": "second example"}])
    at = AppTest.from_file(str(APP), default_timeout=20).run()
    login(at, "anna")
    choice = next(element for element in at.radio if element.label == "Ваша метка")
    assert choice.value is None
    choice.set_value("yes")
    button(at, "Сохранить и перейти дальше").click().run()
    assert not at.exception
    assert store.stats(config.project_id)["human_annotations"] == 1
    next_choice = next(element for element in at.radio if element.label == "Ваша метка")
    assert next_choice.value is None
    button(at, "Завершить работу").click().run()
    login(at, "boris")
    assert any(element.value == "first example" for element in at.text)


def test_blind_condition_never_calls_get_hint(configured_db, monkeypatch):
    store, config = configured_db
    store.import_items(config.project_id, [{"text": "control example"}])
    original = Store.claim_next

    def claim_blind(self, *args, **kwargs):
        item = original(self, *args, **kwargs)
        if item:
            item["condition"] = "without_hint"
        return item

    def forbidden_hint(*args, **kwargs):
        raise AssertionError("Blind UI must not request model predictions")

    monkeypatch.setattr(Store, "claim_next", claim_blind)
    monkeypatch.setattr(Store, "get_hint", forbidden_hint)
    at = AppTest.from_file(str(APP), default_timeout=20).run()
    login(at, "anna")
    assert not at.exception
    assert any("без подсказки" in element.value for element in at.info)
    assert next(element for element in at.radio if element.label == "Ваша метка").value is None


def test_other_pages_render_without_annotations(configured_db):
    at = AppTest.from_file(str(APP), default_timeout=20).run()
    login(at, "anna")
    for page in ["Статистика", "Экспорт", "Предразметка", "Разногласия", "Проекты и данные"]:
        select_page(at, page)
        assert not at.exception, page


@pytest.mark.parametrize(
    ("project_id", "provenance"),
    [("demo-news20", "Qwen"), ("demo-classification", "учебные примеры")],
)
def test_demo_project_identifies_hint_source(
    configured_db, tmp_path, monkeypatch, project_id, provenance
):
    store, template = configured_db
    config = template.model_copy(
        update={"project_id": project_id, "name": project_id, "demo": True}
    )
    store.init_project(config)
    csv_file = tmp_path / "comparison.csv"
    csv_file.write_text("text,Qwen\nНовость,Sports\n", encoding="utf-8-sig")
    monkeypatch.setattr("ui.app.NEWS20_COMPARISON", csv_file)
    at = AppTest.from_string("from ui.app import main\nmain()", default_timeout=20).run()
    select_page(at, "Статистика")
    at.selectbox(key="project_selector").set_value(project_id).run()
    for page in ("Статистика", "Предразметка", "Проекты и данные"):
        select_page(at, page)
        assert any(provenance in element.value for element in at.caption)
        assert not any("уже сохранены тестовые подсказки" in element.value for element in at.info)
        downloads = {element.proto.label for element in at.get("download_button")}
        assert ("Скачать исходную таблицу 20 новостей (CSV)" in downloads) == (
            page == "Статистика" and project_id == "demo-news20"
        )


@pytest.mark.parametrize("project_id", ["demo-news20", "demo-news20-topics"])
def test_news20_comparison_reads_current_adjudication_from_sqlite(configured_db, project_id):
    store, template = configured_db
    config = template.model_copy(update={"project_id": project_id, "name": "News 20", "demo": True})
    store.init_project(config)
    store.import_items(
        config.project_id,
        [
            {"external_id": "ru01", "text": "Первая новость"},
            {"external_id": "en01", "text": "Second news item"},
        ],
    )
    for name, label in [("demo-A", "yes"), ("demo-B", "no")]:
        disputed = store.claim_next(config.project_id, name)
        store.save_annotation(disputed["id"], name, {"label": label}, None, False)
    store.save_model(disputed["id"], {"label": "yes"}, "Qwen", "test")
    at = AppTest.from_file(str(APP), default_timeout=20).run()
    select_page(at, "Статистика")
    at.selectbox(key="project_selector").set_value(project_id).run()

    def displayed_labels():
        return at.dataframe[0].value.set_index("Источник")["Метка"].to_dict()

    assert at.selectbox(key="news20_item").options == ["ru01", "en01"]
    assert any(element.value == "Первая новость" for element in at.text)
    assert displayed_labels() == {"Qwen": "yes", "demo-A": "yes", "demo-B": "no", "Итог": "—"}
    assert any("Ожидает решения арбитра" in element.value for element in at.caption)
    store.adjudicate(disputed["id"], "reviewer", {"label": "no"})
    at.run()
    assert displayed_labels()["Итог"] == "no"
    assert any("Решение арбитра" in element.value for element in at.caption)

    empty = store.claim_next(config.project_id, "demo-A")
    at.selectbox(key="news20_item").set_value(empty["id"]).run()
    assert set(displayed_labels().values()) == {"—"}
    assert any("Ожидает ответов" in element.value for element in at.caption)
    store.save_annotation(empty["id"], "demo-A", {"label": "no"}, None, False)
    store.claim_next(config.project_id, "demo-B")
    store.save_annotation(empty["id"], "demo-B", {"label": "no"}, None, False)
    at.run()
    assert displayed_labels() == {"Qwen": "—", "demo-A": "no", "demo-B": "no", "Итог": "no"}
    assert any("Согласие разметчиков" in element.value for element in at.caption)
    assert not at.exception


def test_arbitration_confirmation_can_be_submitted(configured_db):
    store, config = configured_db
    store.import_items(config.project_id, [{"text": "a disputed example"}])
    for name, label in [("anna", "yes"), ("boris", "no")]:
        item = store.claim_next(config.project_id, name)
        store.save_annotation(item["id"], name, {"label": label}, 2.0, False)
    at = AppTest.from_file(str(APP), default_timeout=20).run()
    login(at, "reviewer")
    select_page(at, "Разногласия")
    assert not at.exception
    next(element for element in at.radio if element.label == "Итоговая метка").set_value("yes")
    next(
        element
        for element in at.checkbox
        if element.label == "Я проверил(а) текст и оба варианта разметки"
    ).check()
    button(at, "Сохранить решение арбитра").click().run()
    assert not at.exception
    assert store.stats(config.project_id)["adjudicated_items"] == 1


def test_ner_workspace_renders_and_can_submit_no_entities(configured_db):
    store, _ = configured_db
    config = ProjectConfig(
        project_id="ner-demo",
        name="NER demo",
        task="ner",
        labels=["PER", "ORG"],
        instruction="Find named entities.",
    )
    store.init_project(config)
    store.import_items(config.project_id, [{"text": "Nothing to label here."}])
    at = AppTest.from_file(str(APP), default_timeout=20).run()
    login(at, "anna")
    open_project(at, "ner", "ner-demo")
    assert not at.exception
    button(at, "Сохранить и перейти дальше").click().run()
    assert not at.exception
    assert store.stats(config.project_id)["human_annotations"] == 1


@pytest.fixture
def model_api(monkeypatch, respx_mock):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://model.test/v1")
    monkeypatch.setenv("OPENAI_MODEL", "qwen-test")
    respx_mock.get("http://model.test/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "qwen-test"}]})
    )
    return respx_mock.post("http://model.test/v1/chat/completions")


def reply(label):
    return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(label)}}]})


def test_demo_starts_in_main_pane_and_exports_corrected_label(
    configured_db, model_api, monkeypatch
):
    store, cfg = configured_db
    initial = store.stats(cfg.project_id)
    model_api.mock(return_value=reply({"labels": ["business", "technology", "economy"]}))
    downloads = {}
    original_download = st.download_button

    def capture_download(label, data, *args, **kwargs):
        downloads[label] = data
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, "download_button", capture_download)
    at = AppTest.from_file(str(APP)).run()
    assert not at.exception
    assert at.sidebar.radio(key="page").value == "Быстрое демо"
    assert not at.sidebar.text_input
    assert any("Модель готова" in e.value for e in at.sidebar.success)
    article = "A chip maker reported record sales."
    at.main.text_area[0].set_value(article)
    button(at, "Получить подсказку").click().run()
    assert not at.exception
    assert model_api.call_count == 1
    assert article in model_api.calls.last.request.content.decode()
    choice = next(e for e in at.main.radio if e.label == "Ваша метка")
    # Only the model's three topics are offered first, best match preselected.
    assert choice.options[:3] == [
        "Бизнес и компании (лучшее совпадение)",
        "Технологии и IT",
        "Экономика и финансы",
    ]
    assert len(choice.options) == 4
    assert choice.value == "business"
    choice.set_value("economy")
    button(at, "Подтвердить разметку").click().run()
    assert not at.exception
    record = json.loads(downloads["Скачать JSONL"])
    assert record["text"] == article
    assert record["label"] == {"label": "economy"}
    assert record["alternatives"] == ["technology", "economy"]
    assert record["label_names"] == {"economy": "Экономика и финансы"}
    assert model_api.call_count == 1
    assert [row["project_id"] for row in store.list_projects()] == [cfg.project_id]
    assert store.stats(cfg.project_id) == initial


def test_demo_rejects_empty_text_and_recovers_after_service_failure(configured_db, model_api):
    model_api.mock(side_effect=[httpx.Response(503), reply({"labels": ["sport"]})])
    at = AppTest.from_file(str(APP)).run()
    at.main.text_area[0].set_value("   ")
    button(at, "Получить подсказку").click().run()
    assert not at.exception
    assert model_api.call_count == 0
    at.main.text_area[0].set_value("Our team won the final.")
    button(at, "Получить подсказку").click().run()
    assert not at.exception
    assert model_api.call_count == 1
    assert at.error
    button(at, "Получить подсказку").click().run()
    assert not at.exception
    assert next(e for e in at.main.radio if e.label == "Ваша метка").value == "sport"


def test_demo_logs_events_and_counts_session_metrics(configured_db, model_api):
    model_api.mock(
        side_effect=[
            reply({"labels": ["business", "technology"]}),
            httpx.Response(503),
            reply({"labels": ["sport"]}),
        ]
    )
    records: list[logging.LogRecord] = []
    handler = logging.Handler(logging.INFO)
    handler.emit = records.append  # type: ignore[method-assign]
    logger = logging.getLogger("ui.demo")
    logger.addHandler(handler)
    try:
        at = AppTest.from_file(str(APP)).run()
        at.main.text_area[0].set_value("A chip maker reported record sales.")
        button(at, "Получить подсказку").click().run()
        next(e for e in at.main.radio if e.label == "Ваша метка").set_value("technology")
        button(at, "Подтвердить разметку").click().run()
        at.main.text_area[0].set_value("Our team won the final.")
        button(at, "Получить подсказку").click().run()  # The server fails once.
        button(at, "Получить подсказку").click().run()
        button(at, "Подтвердить разметку").click().run()
    finally:
        logger.removeHandler(handler)
    assert not at.exception
    assert [r.event for r in records] == [
        "demo_hint", "demo_confirmed", "demo_hint_failed", "demo_hint", "demo_confirmed",
    ]  # fmt: skip
    assert [r.outcome for r in records if r.event == "demo_confirmed"] == ["corrected", "accepted"]
    assert records[0].text_chars == 35 and records[0].labels == 2
    # Only lengths are logged, never the text someone typed.
    assert not any("chip" in json.dumps(r.__dict__, default=str) for r in records)
    assert at.session_state["demo_stats"] == {
        "hints": 2, "failed": 1, "seconds": at.session_state["demo_stats"]["seconds"],
        "accepted": 1, "corrected": 1, "manual": 0,
    }  # fmt: skip
    shown = {m.label: m.value for m in at.main.metric}
    assert shown["Подсказок получено"] == "2"
    assert shown["Принято без изменений"] == "1"
    assert shown["Исправлено"] == "1"


def test_ner_demo_shows_types_only_after_the_hint(configured_db, model_api):
    model_api.mock(
        side_effect=[
            reply({"entities": [{"text": "Калининград", "label": "LOC"}]}),
            reply({"types": [{"entity": "Калининград", "type": "LOC.city"}]}),
        ]
    )
    at = AppTest.from_file(str(APP)).run()
    next(e for e in at.main.radio if e.label == "Задача").set_value(TASK_NER).run()

    def legend_text() -> str:
        return " ".join(e.value for e in at.main.markdown if "inline-flex" in e.value)

    assert "Люди" not in legend_text() and "Город" not in legend_text()
    assert not any(e.label.startswith("Все типы проекта") for e in at.main.expander)
    at.main.text_area[0].set_value("Литва установит маршруты для проезда россиян в Калининград.")
    button(at, "Получить подсказку").click().run()
    assert not at.exception
    # Only the type found in this text, not the four groups or all 102 types.
    # The legend chip starts with the type name; the preview chip starts with «Калининград».
    assert '#17212b">Город<span' in legend_text() and "Люди" not in legend_text()
    assert any("Типов в этом тексте: 1" in e.value for e in at.main.caption)
    full = next(e for e in at.main.expander if e.label.startswith("Все типы проекта"))
    assert "(102)" in full.label
    assert not any("Качество модели" in e.label for e in at.main.expander)


def test_failed_retry_keeps_confirmed_demo_download(configured_db, model_api):
    model_api.mock(side_effect=[reply({"labels": ["politics", "business"]}), httpx.Response(503)])
    at = AppTest.from_file(str(APP)).run()
    button(at, "Получить подсказку").click().run()
    next(e for e in at.radio if e.label == "Ваша метка").set_value("business")
    button(at, "Подтвердить разметку").click().run()
    button(at, "Получить подсказку").click().run()
    assert not at.exception and at.error
    assert any(e.proto.label == "Скачать JSONL" for e in at.get("download_button"))
    assert at.session_state["demo_result"]["confirmed"] == {"label": "business"}


def test_demo_switches_to_ner_without_reusing_classification(configured_db, model_api):
    model_api.mock(side_effect=[reply({"labels": ["politics"]}), reply({"entities": []})])
    at = AppTest.from_file(str(APP)).run()
    button(at, "Получить подсказку").click().run()
    assert not at.exception
    next(e for e in at.main.radio if e.label == "Задача").set_value(TASK_NER).run()
    assert not at.exception
    assert not any(e.label == "Ваша метка" for e in at.main.radio)
    at.main.text_area[0].set_value("Встреча начинается завтра.")
    button(at, "Получить подсказку").click().run()
    assert not at.exception
    button(at, "Подтвердить разметку").click().run()
    assert not at.exception
    assert any(e.proto.label == "Скачать JSONL" for e in at.get("download_button"))
    assert model_api.call_count == 2


@pytest.mark.parametrize(
    ("task", "filename"),
    [
        (TASK_CLASSIFICATION, "documents-news.jsonl"),
        (TASK_NER, "documents-ner.jsonl"),
    ],
)
def test_demo_switches_to_editable_multiline_documents(configured_db, model_api, task, filename):
    at = AppTest.from_file(str(APP)).run()
    next(e for e in at.radio if e.label == "Задача").set_value(task).run()
    picker = next(e for e in at.selectbox if e.label == "Пример текста")
    docs = read_records(APP.parents[1] / "data/examples" / filename)
    longest = max(docs, key=lambda row: len(row["text"]))
    picker.set_value(longest["title"]).run()
    assert not at.exception
    assert at.text_area[0].value == longest["text"]
    assert "\n\n" in longest["text"]
    edit = longest["text"] + "\n\nМоя заметка."
    at.text_area[0].set_value(edit).run()
    payload = {"label": "sport"} if task == TASK_CLASSIFICATION else {"entities": []}
    model_api.mock(
        return_value=reply({"labels": ["sport"]} if task == TASK_CLASSIFICATION else payload)
    )
    button(at, "Получить подсказку").click().run()
    sent = [
        json.loads(json.loads(c.request.content)["messages"][1]["content"]) for c in model_api.calls
    ]
    assert not any("gold" in data for data in sent)
    if task == TASK_CLASSIFICATION:
        assert [data["text"] for data in sent] == [edit]
    else:  # A long document is labelled in sentence-aligned parts.
        assert len(sent) > 1 and all(data["text"] in edit for data in sent)
        assert sent[-1]["text"].endswith("Моя заметка.")
    button(at, "Подтвердить разметку").click().run()
    assert at.session_state["demo_result"]["confirmed"] == payload
    next(e for e in at.selectbox if e.label == "Пример текста").set_value("Свой текст").run()
    assert at.text_area[0].value == ""
    assert "demo_result" not in at.session_state
    assert not any(e.proto.label == "Скачать JSONL" for e in at.get("download_button"))
    assert not at.exception


def test_demo_manual_ner_after_invalid_suggestion(configured_db, model_api, monkeypatch):
    at = AppTest.from_file(str(APP)).run()
    next(e for e in at.radio if e.label == "Задача").set_value(TASK_NER).run()
    documents = read_records(APP.parents[1] / "data/examples/documents-ner.jsonl")
    article = max(documents, key=lambda row: len(row["text"]))
    next(e for e in at.selectbox if e.label == "Пример текста").set_value(article["title"]).run()
    model_api.mock(return_value=reply({"entities": [{"start": 0, "end": 5, "label": "PER"}]}))
    button(at, "Получить подсказку").click().run()
    assert at.error and not at.exception
    assert model_api.call_count == 3
    assert at.session_state["demo_result"]["suggestion"] is None
    # AppTest exposes data_editor as read-only; supply the row an annotator enters.
    entity = article["gold"]["entities"][-1]
    fragment = article["text"][entity["start"] : entity["end"]]
    occurrence = fragment_occurrences(article["text"], fragment).index(entity["start"]) + 1
    monkeypatch.setattr(
        st, "data_editor", lambda *_args, **_kwargs: rows((fragment, entity["label"], occurrence))
    )
    downloads = {}
    monkeypatch.setattr(
        st, "download_button", lambda label, data, **kwargs: downloads.update({label: data})
    )
    button(at, "Подтвердить разметку").click().run()
    record = json.loads(downloads["Скачать JSONL"])
    assert not at.exception and record["suggestion"] is None and record["model"] is None
    assert record["text"] == article["text"] and record["label"] == {"entities": [entity]}


def test_annotation_offers_ranked_topics_other_topic_and_new_labels(configured_db):
    store, _ = configured_db
    from annotator.config import load_project

    topics = load_project(APP.parents[1] / "project/news.yaml")
    store.init_project(topics)
    store.import_items(topics.project_id, [{"text": "Синоптики обещают снег."}])
    item = store.pending_model_items(topics.project_id)[0]
    store.save_model(item["id"], {"label": "environment"}, "qwen", "v1", alternatives=["society"])
    at = AppTest.from_file(str(APP), default_timeout=20).run()
    login(at, "anna")
    at.selectbox(key="project_selector").set_value(topics.project_id).run()
    assert not at.exception
    assert any("Также подходят: Общество и люди" in e.value for e in at.markdown)
    choice = next(e for e in at.radio if e.label == "Ваша метка")
    assert len(choice.options) == 3  # Two suggestions and «Другая».
    assert choice.value == "environment"
    # A missing topic is added once and becomes available to everyone in the project.
    next(e for e in at.text_input if e.label == "Название").set_value("Зимние виды отдыха")
    button(at, "Добавить метку").click().run()
    assert not at.exception
    assert any("Зимние виды отдыха" in e.value for e in at.success)
    assert "зимние_виды_отдыха" in store.get_project(topics.project_id).labels
    next(e for e in at.radio if e.label == "Ваша метка").set_value("__other__")
    other = next(e for e in at.selectbox if e.label == "Другая метка")
    assert "зимние_виды_отдыха" in other.options or "Зимние виды отдыха" in other.options
    other.set_value("weather")
    button(at, "Сохранить и перейти дальше").click().run()
    assert not at.exception
    with closing(store.connect()) as conn:
        saved = conn.execute(
            "SELECT label_json, hint_accepted FROM annotation WHERE source='human'"
        ).fetchone()
    assert json.loads(saved[0]) == {"label": "weather"} and saved[1] == 0


def test_statistics_and_export_for_detailed_entity_types(configured_db):
    store, _ = configured_db
    from annotator.config import load_project

    types = load_project(APP.parents[1] / "project/ner.yaml")
    store.init_project(types)
    text = "Анна работает в Яндексе."
    store.import_items(types.project_id, [{"text": text}])
    for name, kind in [("anna", "ORG.company"), ("boris", "ORG.other")]:
        item = store.claim_next(types.project_id, name)
        answer = {"entities": [{"start": 16, "end": 23, "label": kind}]}
        store.save_annotation(item["id"], name, answer, 3.0, False)
    at = AppTest.from_file(str(APP), default_timeout=20).run()
    select_page(at, "Статистика")
    open_project(at, "ner", types.project_id)
    assert not at.exception
    metrics = {e.label: e.value for e in at.metric}
    assert metrics["Span F1: человек / человек"] == "0.000"
    assert metrics["Span F1 по группам: человек / человек"] == "1.000"
    usage = next(e.value for e in at.dataframe if "Метка" in e.value.columns)
    assert set(usage["Метка"]) == {"ORG · Компания", "ORG · Другая организация"}
    select_page(at, "Разногласия")
    select_page(at, "Экспорт")
    assert any(e.label.startswith("Только группы") for e in at.checkbox)
    assert not at.exception


@pytest.mark.parametrize(("n", "word"), [(1, "тип"), (2, "типа"), (5, "типов"), (11, "типов"), (21, "тип"), (102, "типа"), (112, "типов")])  # fmt: skip
def test_russian_plural(n, word):
    assert plural(n, "тип", "типа", "типов") == word


@pytest.mark.parametrize("raw", ["  anna ", "Анна К.", "demo-A", "boris_2"])
def test_annotator_name_accepts_short_logins(raw):
    assert annotator_name(raw) == " ".join(raw.split())


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("литва обяза россиян установить", "не для текста"),
        ("a", "не для текста"),
        ("<script>", "не для текста"),
        ("   ", "Введите имя"),
        ("Model", "заняты"),
    ],
)
def test_annotator_name_rejects_sentences_and_reserved_names(raw, message):
    with pytest.raises(ValueError, match=message):
        annotator_name(raw)


def test_annotation_page_explains_where_texts_come_from(configured_db):
    at = AppTest.from_file(str(APP), default_timeout=20).run()
    select_page(at, "Разметка")
    assert any("Тексты не вводятся вручную" in e.value for e in at.main.info)
    field = next(e for e in at.main.text_input if e.label == "Ваше имя (логин)")
    field.set_value("литва обяза россиян установить")
    button(at, "Начать работу").click().run()
    assert any("Быстром демо" in e.value for e in at.main.error)
    assert "username" not in at.session_state


def test_txt_file_is_one_text_named_after_the_file():
    rows = parse_import("Первый абзац.\n\nВторой абзац.\n".encode(), "статья.txt")
    assert rows == [{"text": "Первый абзац.\n\nВторой абзац.", "external_id": "статья.txt"}]
    with pytest.raises(ValueError, match="пуст"):
        parse_import(b"   \n", "empty.txt")


def test_demo_reads_a_text_file_and_explains_problems():
    assert demo_text_from_file("Текст новости.\n".encode(), "news.txt") == "Текст новости."
    with pytest.raises(ValueError, match="UTF-8"):
        demo_text_from_file("Текст".encode("cp1251"), "news.txt")
    with pytest.raises(ValueError, match="символов"):
        demo_text_from_file(("а" * 40000).encode(), "long.txt")


def test_texts_can_be_added_from_the_annotation_page(configured_db):
    store, cfg = configured_db
    at = AppTest.from_file(str(APP), default_timeout=20).run()
    login(at, "anna")
    assert any("свободных заданий" in e.value for e in at.main.success)
    box = next(e for e in at.main.text_area if e.label == "Вставьте текст")
    box.set_value("Сборная выиграла финал.")
    button(at, "Добавить в очередь").click().run()
    assert not at.exception
    assert store.stats(cfg.project_id)["items"] == 1
    assert any("Добавлено текстов: 1" in e.value for e in at.main.success)
    # The new text is served right away.
    assert any(e.value == "Сборная выиграла финал." for e in at.main.text)
    # The same text is not added twice.
    next(e for e in at.main.text_area if e.label == "Вставьте текст").set_value(
        "Сборная выиграла финал."
    )
    button(at, "Добавить в очередь").click().run()
    assert store.stats(cfg.project_id)["items"] == 1
    assert any("уже есть" in e.value for e in at.main.info)


def test_disagreements_open_without_login_and_point_to_disputed_projects(configured_db):
    store, config = configured_db
    other = config.model_copy(update={"project_id": "disputed", "name": "Спорный проект"})
    store.init_project(other)
    store.import_items(other.project_id, [{"text": "a disputed example"}])
    for name, label in [("anna", "yes"), ("boris", "no")]:
        item = store.claim_next(other.project_id, name)
        store.save_annotation(item["id"], name, {"label": label}, 2.0, False)
    at = AppTest.from_file(str(APP), default_timeout=20).run()
    select_page(at, "Разногласия")
    assert not any(e.label == "Ваше имя (логин)" for e in at.main.text_input)
    assert any("спорных текстов нет" in e.value for e in at.success)
    selector = at.selectbox(key="project_selector")
    assert "спорных: 1" in selector.format_func("disputed")
    button(at, "Открыть «Спорный проект» — спорных: 1").click().run()
    assert at.selectbox(key="project_selector").value == "disputed"
    next(e for e in at.radio if e.label == "Итоговая метка").set_value("yes")
    next(e for e in at.checkbox if e.label.startswith("Я проверил")).check()
    button(at, "Сохранить решение арбитра").click().run()
    assert any("имя" in e.value for e in at.error)  # The arbitrator must give a name.
    next(e for e in at.main.text_input if e.label == "Имя арбитра").set_value("Ирина")
    button(at, "Сохранить решение арбитра").click().run()
    assert not at.exception
    assert store.stats(other.project_id)["adjudicated_items"] == 1


def test_upload_widget_limit_matches_the_app_limit():
    import tomllib

    config = tomllib.loads((APP.parents[1] / ".streamlit/config.toml").read_text())
    assert config["server"]["maxUploadSize"] * 1024 * 1024 == MAX_UPLOAD_BYTES


def test_team_pages_start_with_the_same_task_switch_as_the_demo(configured_db):
    store, config = configured_db
    ner = ProjectConfig(
        project_id="ner-x", name="Имена X", task="ner", labels=["PER"], instruction="Find names."
    )
    store.init_project(ner)
    at = AppTest.from_file(str(APP), default_timeout=20).run()
    for page in ["Разметка", "Разногласия", "Статистика", "Экспорт", "Предразметка"]:
        select_page(at, page)
        switch = at.radio(key="task_selector")
        assert switch.options == [TASK_CLASSIFICATION, TASK_NER]  # As in the demo.
        assert switch.value == "classification"
        projects = at.selectbox(key="project_selector")
        assert (projects.value, len(projects.options)) == (config.project_id, 1)
    open_project(at, "ner", "ner-x")
    select_page(at, "Статистика")  # The choice stays when the page changes.
    assert at.radio(key="task_selector").value == "ner"
    assert at.selectbox(key="project_selector").value == "ner-x"


def test_prelabel_page_counts_texts_waiting_for_a_hint(configured_db):
    store, config = configured_db
    store.import_items(config.project_id, [{"text": "first"}, {"text": "second"}])
    total = 2
    at = AppTest.from_file(str(APP), default_timeout=20).run()
    select_page(at, "Предразметка")
    metrics = {e.label: e.value for e in at.metric}
    assert metrics == {
        "Текстов в проекте": str(total),
        "С подсказкой": "0",
        "Ожидают подсказки": str(total),
    }
    for item in store.pending_model_items(config.project_id):
        store.save_model(item["id"], {"label": "yes"}, "m", "v")
    at.run()
    assert {e.label: e.value for e in at.metric}["Ожидают подсказки"] == "0"
    assert any("уже есть подсказки" in e.value for e in at.success)
