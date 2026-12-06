"""Long texts: NER in sentence-aligned parts, types in small batches, topics from the lead."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx

import annotator.prelabel as worker
from annotator.config import load_project, validate_label
from annotator.db import Store

ROOT = Path(__file__).resolve().parents[1]
CHAT = "http://llm.test/v1/chat/completions"


def chat(content: object) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(content)}}]})


def user_data(request: httpx.Request) -> dict:
    return json.loads(json.loads(request.content)["messages"][1]["content"])


def test_parts_follow_sentences_and_keep_initials_and_abbreviations() -> None:
    first = "Поэт А. С. Пушкин жил в г. Москва на Арбате. " * 6
    second = "Второй абзац про Казань и Волгу! Ещё одно предложение?"
    text = first + "\n\n" + second
    parts = worker.ner_parts(text, limit=200)
    assert len(parts) > 1
    assert all(end - start <= 200 for start, end in parts)
    pieces = [text[start:end] for start, end in parts]
    # No part starts or ends inside «А. С. Пушкин» or «г. Москва».
    assert all(
        piece.strip().startswith("Поэт") or piece.strip().startswith("Второй") for piece in pieces
    )
    assert pieces[-1].endswith(second)  # Short paragraphs may share a part.
    # Parts are in order, do not overlap and cover every non-space character.
    covered = "".join(pieces)
    assert covered.replace(" ", "").replace("\n", "") == text.replace(" ", "").replace("\n", "")


def test_short_text_is_one_part_and_one_long_sentence_is_not_cut() -> None:
    assert worker.ner_parts("Анна живёт в Казани.") == [(0, 20)]
    sentence = "Слово " * 120
    assert worker.ner_parts(sentence, limit=100) == [(0, len(sentence.rstrip()))]


@respx.mock
def test_long_ner_text_is_labelled_part_by_part_with_offsets_in_the_full_text(llm_env) -> None:
    config = load_project(ROOT / "project/ner.yaml")
    one = "Анна Белова работает в Казани. " * 16
    two = "Илья Озеров приехал в Омск."
    text = one + "\n" + two
    route = respx.post(CHAT).mock(
        side_effect=[
            chat({"entities": [{"text": "Анна Белова", "label": "PER"}, {"text": "Казани", "label": "LOC"}]}),
            chat({"types": [{"entity": "Анна Белова", "type": "PER.other"}, {"entity": "Казани", "type": "LOC.city"}]}),
            chat({"entities": [{"text": "Илья Озеров", "label": "PER"}, {"text": "Омск", "label": "LOC"}]}),
            chat({"types": [{"entity": "Илья Озеров", "type": "PER.athlete"}, {"entity": "Омск", "type": "LOC.city"}]}),
        ]
    )  # fmt: skip
    label = worker.predict_label(config, text, worker.OpenAIChatClient())
    assert route.call_count == 4
    found = [(text[e["start"] : e["end"]], e["label"]) for e in label["entities"]]
    assert found[-2:] == [("Илья Озеров", "PER.athlete"), ("Омск", "LOC.city")]
    assert found.count(("Казани", "LOC.city")) == 16
    assert validate_label(config, text, label) == label
    # Each request carried only its own part of the text.
    assert "Омск" not in user_data(route.calls[0].request)["text"]
    assert user_data(route.calls[2].request)["text"] == two


@respx.mock
def test_many_names_are_typed_in_small_batches(llm_env) -> None:
    config = load_project(ROOT / "project/ner.yaml")
    cities = ["Тула", "Омск", "Тверь", "Пермь", "Курск", "Псков", "Орёл", "Сочи", "Уфа", "Чита"]
    text = "Маршрут: " + ", ".join(cities) + "."
    typed = [{"entity": c, "type": "LOC.city"} for c in cities]
    route = respx.post(CHAT).mock(
        side_effect=[
            chat({"entities": [{"text": c, "label": "LOC"} for c in cities]}),
            chat({"types": typed[: worker.TYPE_BATCH]}),
            chat({"types": typed[worker.TYPE_BATCH :]}),
        ]
    )
    label = worker.predict_label(config, text, worker.OpenAIChatClient())
    assert route.call_count == 3
    sizes = [len(user_data(call.request)["entities"]) for call in route.calls[1:]]
    assert sizes == [worker.TYPE_BATCH, len(cities) - worker.TYPE_BATCH]
    assert {e["label"] for e in label["entities"]} == {"LOC.city"}


def test_topic_prompt_reads_only_the_lead_of_a_very_long_text() -> None:
    config = load_project(ROOT / "project/news.yaml")
    text = "А" * worker.CLASSIFY_MAX_CHARS + "ХВОСТ"
    content = json.loads(worker.build_messages(config, text)[1]["content"])
    assert content["text"] == "А" * worker.CLASSIFY_MAX_CHARS


@pytest.mark.parametrize("length", [100, worker.NER_PART_CHARS])
def test_texts_up_to_the_limit_keep_the_single_request_path(length: int) -> None:
    text = ("Анна. " * length)[:length]
    assert len(worker.ner_parts(text)) == 1


@respx.mock
def test_a_part_with_a_repeat_loop_is_redone_sentence_by_sentence(llm_env) -> None:
    config = load_project(ROOT / "project/ner.yaml")
    filler = "Анна Белова работает в Казани. " * 16
    loop = "Ректор Ленар Сафин и директор Анна Ковалёва выступили. Форум пройдёт в Омске."
    text = filler + "\n" + loop
    looped = '{"entities": [' + '{"text": "Ленар Сафин", "label": "PER"}, ' * 40
    route = respx.post(CHAT).mock(
        side_effect=[
            chat({"entities": [{"text": "Казани", "label": "LOC"}]}),
            chat({"types": [{"entity": "Казани", "type": "LOC.city"}]}),
            httpx.Response(200, json={"choices": [{"message": {"content": looped}}]}),
            chat({"entities": [{"text": "Ленар Сафин", "label": "PER"}, {"text": "Анна Ковалёва", "label": "PER"}]}),
            chat({"types": [{"entity": "Ленар Сафин", "type": "PER.other"}, {"entity": "Анна Ковалёва", "type": "PER.other"}]}),
            chat({"entities": [{"text": "Омске", "label": "LOC"}]}),
            chat({"types": [{"entity": "Омске", "type": "LOC.city"}]}),
        ]
    )  # fmt: skip
    label = worker.predict_label(config, text, worker.OpenAIChatClient())
    assert route.call_count == 7
    found = [text[e["start"] : e["end"]] for e in label["entities"]]
    assert found[-3:] == ["Ленар Сафин", "Анна Ковалёва", "Омске"]
    assert user_data(route.calls[3].request)["text"].endswith("выступили.")


@pytest.mark.parametrize("project", ["news", "ner"])
@respx.mock
def test_document_over_32000_chars_is_prelabelled_and_cached(tmp_path, llm_env, project) -> None:
    config = load_project(ROOT / "project" / f"{project}.yaml")
    text = "Анна в Омске. " * 2300 + "Илья в Туле."
    assert len(text) > 32000
    store = Store(tmp_path / "annotations.sqlite3")
    store.init_project(config)
    store.import_items(config.project_id, [{"text": text}])
    item = store.pending_model_items(config.project_id)[0]

    def answer(request: httpx.Request) -> httpx.Response:
        data = user_data(request)
        if project == "news":
            return chat({"labels": ["society", "lifestyle"]})
        if "entities" in data:
            return chat({"types": [{"entity": "Туле", "type": "LOC.city"}]})
        entities = [{"text": "Туле", "label": "LOC"}] if "Туле" in data["text"] else []
        return chat({"entities": entities})

    route = respx.post(CHAT).mock(side_effect=answer)
    client = worker.OpenAIChatClient()
    summary = worker.prelabel(store, config.project_id, client=client)
    assert summary["status"] == "completed", summary["errors"]
    assert summary["succeeded"] == 1 and summary["cache_hits"] == 0
    expected = (
        {"label": {"label": "society"}, "alternatives": ["lifestyle"]}
        if project == "news"
        else {
            "label": {"entities": [{"start": 32207, "end": 32211, "label": "LOC.city"}]},
            "alternatives": [],
        }
    )
    hint = store.get_hint(item["id"])
    assert hint is not None and hint["label"] == expected["label"]
    assert hint["alternatives"] == expected["alternatives"]
    sent = [user_data(call.request)["text"] for call in route.calls]
    if project == "news":
        assert sent == [text[:6000]]
    else:
        assert len(sent) > 1 and all(len(piece) <= 500 for piece in sent)
        assert sent[-1].endswith("Илья в Туле.")
    calls = route.call_count
    assert worker._predict(store, config, text, client, 0) == (expected, True)
    assert route.call_count == calls


@respx.mock
def test_larger_typing_budget_does_not_reuse_truncated_prediction(tmp_path, llm_env) -> None:
    config = load_project(ROOT / "project/ner.yaml")
    cities = ["Тула", "Омск", "Тверь", "Пермь", "Курск", "Псков", "Орёл", "Сочи"]
    text = ", ".join(cities) + "."
    store = Store(tmp_path / "annotations.sqlite3")

    def answer(request: httpx.Request) -> httpx.Response:
        if "entities" not in user_data(request):
            return chat({"entities": [{"text": city, "label": "LOC"} for city in cities]})
        if json.loads(request.content)["max_tokens"] < 384:
            return chat({"types": []})
        return chat({"types": [{"entity": city, "type": "LOC.city"} for city in cities]})

    route = respx.post(CHAT).mock(side_effect=answer)
    settings = worker.OpenAIChatClient().settings
    low = worker.OpenAIChatClient(settings.model_copy(update={"max_tokens": 256}))
    high = worker.OpenAIChatClient(settings.model_copy(update={"max_tokens": 512}))
    first, cached = worker._predict(store, config, text, low, 0)
    assert not cached
    assert {e["label"] for e in first["label"]["entities"]} == {"LOC.other"}
    second, cached = worker._predict(store, config, text, high, 0)
    assert not cached
    assert len(second["label"]["entities"]) == 8
    assert {e["label"] for e in second["label"]["entities"]} == {"LOC.city"}
    assert [json.loads(c.request.content)["max_tokens"] for c in route.calls] == [
        192,
        256,
        192,
        384,
    ]
    assert worker._predict(store, config, text, high, 0) == (second, True)
    assert route.call_count == 4


@pytest.mark.parametrize("project", ["news", "ner"])
def test_long_text_cache_tracks_full_text_and_project_prompt(llm_env, project) -> None:
    config = load_project(ROOT / "project" / f"{project}.yaml")
    settings = worker.OpenAIChatClient().settings
    text = "Анна в Омске. " * 2300 + "Тула."
    key = worker.cache_key(config, text, settings)
    assert key != worker.cache_key(config, text[:-5] + "Пермь.", settings)
    changed = config.model_copy(update={"model_instruction": "Use another annotation policy."})
    assert key != worker.cache_key(changed, text, settings)
    changed = config.model_copy(update={"prompt_version": "next"})
    assert key != worker.cache_key(changed, text, settings)
    assert key != worker.cache_key(config, text, settings, variant=1)
