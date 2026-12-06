"""English and Russian texts through the whole pipeline; the model API is mocked with respx."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
import respx

import annotator.prelabel as worker
from annotator.config import ProjectConfig
from annotator.db import Store
from annotator.exporters import export_data, tokens_and_tags
from annotator.reports import cohen_kappa

API = "http://llm.test/v1/chat/completions"


def chat(content: dict[str, Any]) -> httpx.Response:
    message = {"content": json.dumps(content, ensure_ascii=False)}
    return httpx.Response(200, json={"choices": [{"message": message}]})


def surfaces(text: str, label: dict[str, Any]) -> list[tuple[str, str]]:
    return [(text[e["start"] : e["end"]], e["label"]) for e in label["entities"]]


ALIGNMENT_CASES = [
    pytest.param(
        "Alice joined Google in London.",
        [("Alice", "PER"), ("Google", "ORG"), ("London", "LOC")],
        [("Alice", "PER"), ("Google", "ORG"), ("London", "LOC")],
        id="en-basic",
    ),
    pytest.param(
        "Ольга выступила в Казани.",
        [("Ольга", "PER"), ("Казани", "LOC")],
        [("Ольга", "PER"), ("Казани", "LOC")],
        id="ru-inflected-form",
    ),
    pytest.param(
        "Компания «Северный ветер» открыла офис в Омске.",
        [("«Северный ветер»", "ORG"), ("Омске", "LOC")],
        [("Северный ветер", "ORG"), ("Омске", "LOC")],
        id="ru-guillemets-stripped",
    ),
    pytest.param(
        "Anna met Anna Petrova. Later Anna left.",
        [("Anna", "PER"), ("Anna Petrova", "PER")],
        [("Anna", "PER"), ("Anna Petrova", "PER"), ("Anna", "PER")],
        id="en-longest-span-wins-and-repeats",
    ),
    pytest.param(
        "Он ушёл в Москву.",
        [("в", "LOC"), ("Москву", "LOC")],
        [("Москву", "LOC")],
        id="ru-preposition-is-not-a-name",
    ),
    pytest.param(
        "Paris is far from Tokyo.",
        [("Berlin", "LOC"), ("PARIS", "LOC")],
        [("Paris", "LOC")],
        id="en-hallucination-dropped-case-fallback",
    ),
    pytest.param(
        "🙂 Анна здесь.",
        [("Анна", "PER")],
        [("Анна", "PER")],
        id="ru-emoji-offsets",
    ),
    pytest.param("The meeting starts tomorrow.", [], [], id="en-no-entities"),
    pytest.param("Встреча начнётся завтра.", [], [], id="ru-no-entities"),
]


@pytest.mark.parametrize(("text", "model_entities", "expected"), ALIGNMENT_CASES)
def test_alignment_turns_copied_strings_into_offsets(
    ner_config: ProjectConfig,
    text: str,
    model_entities: list[tuple[str, str]],
    expected: list[tuple[str, str]],
) -> None:
    payload = {"entities": [{"text": t, "label": lab} for t, lab in model_entities]}
    result = worker.align_entities(ner_config, text, payload)
    assert surfaces(text, result) == expected


@pytest.mark.parametrize(
    ("text", "term", "expected_start"),
    [("Alice joined Google in London.", "in", 20), ("Мы в Казани, а он в пути.", "в", 3)],
    ids=["en", "ru"],
)
def test_alignment_never_matches_inside_a_word(text: str, term: str, expected_start: int) -> None:
    config = ProjectConfig(
        project_id="terms", name="Terms", task="ner", labels=["TERM"], instruction="Find terms"
    )
    result = worker.align_entities(config, text, {"entities": [{"text": term, "label": "TERM"}]})
    # Only separate words match: never "in" inside "joined" or "в" inside "Казани".
    assert all(text[e["start"] : e["end"]] == term for e in result["entities"])
    assert result["entities"][0]["start"] == expected_start
    assert len(result["entities"]) == text.split().count(term)


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        ({"entities": [{"start": 0, "end": 4, "label": "PER"}]}, "text"),
        ({"entities": "Anna"}, "Expected"),
        ({"label": "PER"}, "Expected"),
    ],
)
def test_alignment_rejects_wrong_shapes(
    ner_config: ProjectConfig, payload: dict[str, Any], error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        worker.align_entities(ner_config, "Анна здесь.", payload)


def test_prompt_contains_no_offsets_and_both_language_examples(ner_config: ProjectConfig) -> None:
    system, user = worker.build_messages(ner_config, "Анна живёт в Туле.")
    assert "Олег Смирнов" in system["content"] and "Anna Petrova" in system["content"]
    data = json.loads(user["content"])
    assert data["text"] == "Анна живёт в Туле."
    assert "tokens_with_character_offsets" not in data
    entity_schema = data["schema"]["properties"]["entities"]["items"]
    assert entity_schema["required"] == ["text", "label"]


def test_few_shot_example_is_skipped_for_custom_labels() -> None:
    config = ProjectConfig(
        project_id="drugs", name="Drugs", task="ner", labels=["DRUG"], instruction="Find drugs"
    )
    assert "Олег Смирнов" not in worker.build_messages(config, "aspirin")[0]["content"]


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("The national team won the football final after extra time.", "Sports"),
        ("Сборная выиграла финал чемпионата мира по хоккею.", "Sports"),
        ("Shares of the chip maker rose after record quarterly sales.", "Business"),
        ("Центральный банк сохранил ключевую ставку на прежнем уровне.", "Business"),
        ("Astronomers found water vapour on a distant exoplanet.", "Sci/Tech"),
        ("Учёные представили новый квантовый процессор.", "Sci/Tech"),
    ],
    ids=["en-sports", "ru-sports", "en-business", "ru-business", "en-tech", "ru-tech"],
)
@respx.mock
def test_classification_batch_in_both_languages(
    tmp_path, news_config: ProjectConfig, llm_env: None, text: str, label: str
) -> None:
    route = respx.post(API).mock(return_value=chat({"label": label}))
    store = Store(tmp_path / "db.sqlite3")
    store.init_project(news_config)
    store.import_items("news", [{"text": text}])
    summary = worker.prelabel(store, "news")
    assert summary["succeeded"] == 1 and not summary["errors"]
    sent = json.loads(json.loads(route.calls.last.request.content)["messages"][1]["content"])
    assert sent["text"] == text  # Cyrillic is sent as-is, not escaped or transliterated.
    item = store.pending_model_items("news")
    assert item == []  # The hint is stored, so nothing is pending.


@pytest.mark.parametrize(
    ("text", "model_entities", "expected_conll"),
    [
        (
            "Barack Obama visited Berlin.",
            [("Barack Obama", "PER"), ("Berlin", "LOC")],
            ["Barack\tB-PER", "Obama\tI-PER", "visited\tO", "Berlin\tB-LOC", ".\tO"],
        ),
        (
            "Герман Греф приехал в Новосибирск.",
            [("Герман Греф", "PER"), ("Новосибирск", "LOC")],
            ["Герман\tB-PER", "Греф\tI-PER", "приехал\tO", "в\tO", "Новосибирск\tB-LOC", ".\tO"],
        ),
    ],
    ids=["en", "ru"],
)
@respx.mock
def test_ner_from_model_to_conll_export(
    tmp_path,
    ner_config: ProjectConfig,
    llm_env: None,
    text: str,
    model_entities: list[tuple[str, str]],
    expected_conll: list[str],
) -> None:
    respx.post(API).mock(
        return_value=chat({"entities": [{"text": t, "label": lab} for t, lab in model_entities]})
    )
    store = Store(tmp_path / "db.sqlite3")
    store.init_project(ner_config)
    store.import_items("ner", [{"text": text}])
    assert worker.prelabel(store, "ner")["succeeded"] == 1
    item = store.claim_next("ner", "anna")
    hint = store.get_hint(item["id"])
    assert surfaces(text, hint["label"]) == model_entities
    # Two annotators accept the hint, so the text becomes consensus and is exported.
    store.save_annotation(item["id"], "anna", hint["label"], 3.0, True)
    store.claim_next("ner", "boris")
    store.save_annotation(item["id"], "boris", hint["label"], 4.0, True)
    output = tmp_path / "out.conll"
    assert export_data(store, "ner", output, format="conll") == 1
    lines = [line for line in output.read_text("utf-8").splitlines() if line and line[0] != "#"]
    assert lines == expected_conll


@pytest.mark.parametrize(
    "text",
    ["Anna Petrova works at Yandex in Kazan.", "Анна Петрова работает в «Яндексе» в Казани."],
    ids=["en", "ru"],
)
def test_bio_tokens_cover_every_character_of_entities(text: str) -> None:
    words = [w for w in text.replace("«", " ").replace("»", " ").split() if w[0].isupper()]
    entities = []
    for word, label in zip(words, ["PER", "PER", "ORG", "LOC"], strict=True):
        start = text.index(word.strip("."))
        entities.append({"start": start, "end": start + len(word.strip(".")), "label": label})
    tokens = tokens_and_tags(text, {"entities": entities})
    tagged = [t["text"] for t in tokens if t["tag"] != "O"]
    assert tagged == [w.strip(".") for w in words]


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        (["Sports", "World", "Business"], ["Sports", "World", "Business"], 1.0),
        (["Спорт", "Мир", "Спорт", "Мир"], ["Спорт", "Спорт", "Мир", "Мир"], 0.0),
    ],
    ids=["en-perfect", "ru-chance"],
)
def test_kappa_does_not_depend_on_label_language(
    left: list[str], right: list[str], expected: float
) -> None:
    assert cohen_kappa(left, right)["kappa"] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("text", "model_entities", "expected"),
    [
        (
            "Like African wild dogs and dingoes, dholes avoid prey near Kenya.",
            [("dingoes", "ORG"), ("dholes", "PER"), ("Kenya", "LOC")],
            [("Kenya", "LOC")],
        ),
        (
            "She trained in China before the 1991 season.",
            [("She", "PER"), ("1991 season", "MISC"), ("China", "LOC")],
            [("China", "LOC")],
        ),
        (
            "Оно было одобрено магазином App Store для студентов.",
            [("Оно", "MISC"), ("студентов", "PER"), ("App Store", "ORG")],
            [("App Store", "ORG")],
        ),
        ("Компания eBay открыла офис.", [("eBay", "ORG")], [("eBay", "ORG")]),
    ],
    ids=["en-common-nouns", "en-pronoun-and-date", "ru-pronoun-and-noun", "mixed-case-name"],
)
def test_name_types_drop_lowercase_words_and_pronouns(
    ner_config: ProjectConfig,
    text: str,
    model_entities: list[tuple[str, str]],
    expected: list[tuple[str, str]],
) -> None:
    payload = {"entities": [{"text": t, "label": lab} for t, lab in model_entities]}
    assert surfaces(text, worker.align_entities(ner_config, text, payload)) == expected


def test_custom_labels_keep_lowercase_terms() -> None:
    config = ProjectConfig(
        project_id="drugs", name="Drugs", task="ner", labels=["DRUG"], instruction="Find drugs"
    )
    text = "Пациенту назначили aspirin и ибупрофен."
    payload = {
        "entities": [{"text": "aspirin", "label": "DRUG"}, {"text": "ибупрофен", "label": "DRUG"}]
    }
    assert surfaces(text, worker.align_entities(config, text, payload)) == [
        ("aspirin", "DRUG"),
        ("ибупрофен", "DRUG"),
    ]


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (
            (
                '{"entities": [{"text": "Apple", "label": "ORG"}, {"text": "App Store", "label": "ORG"},'
                ' {"text": "App Store", "label": "LOC"}, {"text": "App St'
            ),
            [("Apple", "ORG"), ("App Store", "ORG"), ("App Store", "LOC")],
        ),
        (
            '```json\n{"entities": [{"text": "Олег \\"Смирнов\\"", "label": "PER"}, {"te',
            [('Олег "Смирнов"', "PER")],
        ),
    ],
    ids=["en-repetition-loop", "ru-escaped-quotes-in-fence"],
)
def test_salvage_keeps_complete_objects_of_cut_answer(
    response: str, expected: list[tuple[str, str]]
) -> None:
    salvaged = worker.salvage_entities(response)
    assert salvaged is not None
    assert [(e["text"], e["label"]) for e in salvaged["entities"]] == expected


@pytest.mark.parametrize("response", ['{"label": "Sports"', "Sorry, I cannot help.", ""])
def test_salvage_ignores_answers_in_other_formats(response: str) -> None:
    assert worker.salvage_entities(response) is None


@respx.mock
def test_truncated_ner_answer_is_used_without_retry(
    ner_config: ProjectConfig, llm_env: None
) -> None:
    text = "Приложение одобрил магазин App Store компании Apple."
    looping = (
        '{"entities": [{"text": "Apple", "label": "ORG"}'
        + ', {"text": "App Store", "label": "ORG"}' * 40
    )
    route = respx.post(API).mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": {"content": looping[:900]}}]}
        )
    )
    label = worker.predict_label(ner_config, text, worker.OpenAIChatClient())
    assert route.call_count == 1
    assert surfaces(text, label) == [("App Store", "ORG"), ("Apple", "ORG")]
    sent = json.loads(route.calls.last.request.content)
    assert sent["max_tokens"] == worker.max_new_tokens(ner_config, text) == 192


@pytest.mark.parametrize(("length", "expected"), [(10, 192), (1000, 628), (5000, 1024)])
def test_ner_token_budget_grows_with_text_and_is_capped(
    ner_config: ProjectConfig, length: int, expected: int
) -> None:
    assert worker.max_new_tokens(ner_config, "a" * length) == expected


@pytest.mark.parametrize(
    ("text", "model_entities", "expected"),
    [
        (
            "Anna Petrova moved to Berlin in 2019.",
            [("Anna Petrova", "PER"), ("2019", "DATE"), ("Berlin", "LOC")],
            [("Anna Petrova", "PER"), ("Berlin", "LOC")],
        ),
        (
            "В 2019 году Олег Смирнов переехал в Казань.",
            [("2019", "NUM"), ("Олег Смирнов", "PER"), ("Казань", "LOC"), ("переехал", "VERB")],
            [("Олег Смирнов", "PER"), ("Казань", "LOC")],
        ),
    ],
    ids=["en", "ru"],
)
@respx.mock
def test_unknown_model_types_are_dropped_and_valid_spans_kept(
    ner_config: ProjectConfig,
    llm_env: None,
    caplog: pytest.LogCaptureFixture,
    text: str,
    model_entities: list[tuple[str, str]],
    expected: list[tuple[str, str]],
) -> None:
    answer = {"entities": [{"text": t, "label": lab} for t, lab in model_entities]}
    route = respx.post(API).mock(return_value=chat(answer))
    with caplog.at_level("WARNING", logger="annotator.prelabel"):
        label = worker.predict_label(ner_config, text, worker.OpenAIChatClient())
    assert route.call_count == 1  # No retry: the answer is usable.
    assert surfaces(text, label) == expected
    events = [
        r for r in caplog.records if getattr(r, "event", None) == "ner_unknown_labels_dropped"
    ]
    assert len(events) == 1
    unknown = sorted({lab for _, lab in model_entities} - set(ner_config.labels))
    assert sorted(events[0].dropped_labels) == unknown


def test_human_annotation_with_unknown_type_is_still_rejected(ner_config: ProjectConfig) -> None:
    from annotator.config import validate_label

    human = {"entities": [{"start": 0, "end": 4, "label": "ANIMAL"}]}
    with pytest.raises(ValueError, match="Unknown entity type"):
        validate_label(ner_config, "Анна здесь.", human)


@pytest.mark.parametrize(
    ("text", "model_entities", "expected"),
    [
        pytest.param(
            "Однако Москва отказалась.",
            [("Однако", "MISC"), ("Москва", "LOC")],
            [("Москва", "LOC")],
            id="ru-first-word-misc",
        ),
        pytest.param(
            "Он вернулся. Затем «Спартак» выиграл.",
            [("Затем", "MISC"), ("Спартак", "ORG")],
            [("Спартак", "ORG")],
            id="ru-after-full-stop",
        ),
        pytest.param(
            "The Beatles played in Hamburg.",
            [("The", "MISC"), ("Beatles", "ORG"), ("Hamburg", "LOC")],
            [("Beatles", "ORG"), ("Hamburg", "LOC")],
            id="en-article",
        ),
        pytest.param(
            "Tindall scored twice.",
            [("Tindall", "PER")],
            [("Tindall", "PER")],
            id="en-first-word-person-kept",
        ),
        pytest.param(
            "Final Fantasy VII was a hit in Japan.",
            [("Final Fantasy VII", "MISC"), ("Japan", "LOC")],
            [("Final Fantasy VII", "MISC"), ("Japan", "LOC")],
            id="en-multiword-misc-kept",
        ),
    ],
)
def test_single_word_misc_at_sentence_start_is_dropped(
    ner_config: ProjectConfig,
    text: str,
    model_entities: list[tuple[str, str]],
    expected: list[tuple[str, str]],
) -> None:
    payload = {"entities": [{"text": t, "label": lab} for t, lab in model_entities]}
    assert surfaces(text, worker.align_entities(ner_config, text, payload)) == expected


@pytest.mark.parametrize(
    ("text", "surface", "label"),
    [
        ("Компания не соблюдает шведских бизнес-традиций.", "Шведских Бизнес-Традиций", "MISC"),
        ("He bought a machine gun.", "Machine", "MISC"),
    ],
    ids=["ru", "en"],
)
def test_name_filter_checks_the_matched_text_not_the_model_string(
    ner_config: ProjectConfig, text: str, surface: str, label: str
) -> None:
    payload = {"entities": [{"text": surface, "label": label}]}
    assert worker.align_entities(ner_config, text, payload)["entities"] == []
