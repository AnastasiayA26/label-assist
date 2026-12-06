"""The NER benchmark runs in resumable batches; the model API is mocked."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from scripts.benchmark_ner import main

ROWS = [
    {
        "external_id": "en-1",
        "lang": "en",
        "text": "Alice met Bob.",
        "gold": {
            "entities": [
                {"start": 0, "end": 5, "label": "PER"},
                {"start": 10, "end": 13, "label": "PER"},
            ]
        },
    },
    {
        "external_id": "ru-1",
        "lang": "ru",
        "text": "Анна в Туле.",
        "gold": {
            "entities": [
                {"start": 0, "end": 4, "label": "PER"},
                {"start": 7, "end": 11, "label": "LOC"},
            ]
        },
    },
]


def answer(*entities: tuple[str, str]) -> httpx.Response:
    content = json.dumps({"entities": [{"text": t, "label": lab} for t, lab in entities]})
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


@respx.mock
def test_benchmark_resumes_from_checkpoint_and_scores_both_languages(
    tmp_path, llm_env: None
) -> None:
    cases = tmp_path / "cases.jsonl"
    cases.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ROWS), "utf-8")
    output = tmp_path / "report.json"
    route = respx.post("http://llm.test/v1/chat/completions").mock(
        side_effect=[answer(("Alice", "PER")), answer(("Анна", "PER"), ("Туле", "LOC"))]
    )
    args = [str(cases), "--output", str(output), "--max-texts", "1"]
    assert main(args) == 3  # One batch done, more remain.
    assert not output.exists()
    assert len(output.with_suffix(".partial.jsonl").read_text("utf-8").splitlines()) == 1
    assert main(args) == 0  # Resumes with the second text only.
    assert route.call_count == 2
    assert not output.with_suffix(".partial.jsonl").exists()
    summary = json.loads(output.read_text("utf-8"))["summary"]
    strict = {k: v for k, v in summary["en"]["all"].items() if not isinstance(v, dict)}
    assert strict == {
        "n": 1,
        "valid": 1,
        "tp": 1,
        "fp": 0,
        "fn": 1,
        "precision": 1.0,
        "recall": 0.5,
        "f1": pytest.approx(2 / 3),
    }
    assert summary["ru"]["all"]["f1"] == 1.0


@respx.mock
def test_topic_benchmark_resumes_and_scores_accuracy_by_language(tmp_path, llm_env: None) -> None:
    from scripts.benchmark_topics import main as topics_main

    rows = [
        {"external_id": "en-1", "lang": "en", "split": "test", "text": "Parliament passed the law.",
         "gold": {"label": "politics"}},
        {"external_id": "ru-1", "lang": "ru", "split": "test", "text": "«Зенит» выиграл матч.",
         "gold": {"label": "sports"}},
    ]  # fmt: skip
    cases = tmp_path / "cases.jsonl"
    cases.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), "utf-8")
    output = tmp_path / "topics.json"

    def label(value: str) -> httpx.Response:
        content = json.dumps({"label": value})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    respx.post("http://llm.test/v1/chat/completions").mock(
        side_effect=[label("health"), label("sports")]
    )
    args = [str(cases), "--output", str(output)]  # Default project: SIB-200 topics.
    assert topics_main([*args, "--max-texts", "1"]) == 3
    assert topics_main(args) == 0
    summary = json.loads(output.read_text("utf-8"))["summary"]
    assert summary["en"]["all"]["accuracy"] == 0.0
    assert summary["en"]["all"]["macro_f1"] == 0.0
    assert summary["ru"]["splits"]["test"] == {
        "n": 1, "valid": 1, "correct": 1, "accuracy": 1.0, "macro_f1": 1.0,
    }  # fmt: skip


def test_topic_benchmark_rejects_ner_project(tmp_path) -> None:
    from scripts.benchmark_topics import main as topics_main

    cases = tmp_path / "cases.jsonl"
    cases.write_text("", "utf-8")
    with pytest.raises(SystemExit):
        topics_main([str(cases), "--project", "project/ner.yaml", "--output", str(tmp_path / "x")])


def _case(gold: list[tuple[int, int, str]], predicted: list[tuple[int, int, str]] | None) -> dict:
    def entities(spans: list[tuple[int, int, str]]) -> dict:
        return {"entities": [{"start": a, "end": b, "label": lab} for a, b, lab in spans]}

    return {
        "gold": entities(gold),
        "prediction": None if predicted is None else entities(predicted),
    }


@pytest.mark.parametrize(
    ("gold", "predicted", "strict", "span", "overlap"),
    [
        pytest.param([(0, 4, "PER")], [(0, 4, "PER")], 1.0, 1.0, 1.0, id="exact"),
        pytest.param([(0, 4, "LOC")], [(0, 4, "MISC")], 0.0, 1.0, 1.0, id="wrong-type"),
        # «Спартак» vs gold «« Спартак » Москва»: same place, other boundaries.
        pytest.param([(0, 18, "ORG")], [(2, 9, "ORG")], 0.0, 0.0, 1.0, id="boundary"),
        pytest.param([(0, 4, "PER")], [(0, 4, "PER"), (10, 17, "MISC")], 2 / 3, 2 / 3, 2 / 3,
                     id="extra-span"),
        pytest.param([(0, 4, "PER"), (10, 17, "LOC")], [], 0.0, 0.0, 0.0, id="missed"),
        pytest.param([(0, 4, "PER")], None, 0.0, 0.0, 0.0, id="invalid-answer"),
        # One long prediction covering two gold names matches only one of them.
        pytest.param([(0, 4, "PER"), (5, 9, "PER")], [(0, 9, "PER")], 0.0, 0.0, 2 / 3,
                     id="one-to-one"),
    ],
)  # fmt: skip
def test_ner_scores_strict_and_softer_measures(
    gold: list[tuple[int, int, str]],
    predicted: list[tuple[int, int, str]] | None,
    strict: float,
    span: float,
    overlap: float,
) -> None:
    from scripts.benchmark_ner import score

    result = score([_case(gold, predicted)])
    assert result["f1"] == pytest.approx(strict)
    assert result["span_any_type"]["f1"] == pytest.approx(span)
    assert result["overlap_any_type"]["f1"] == pytest.approx(overlap)


def test_rescore_recomputes_summary_without_calling_the_model(tmp_path) -> None:
    from scripts.benchmark_ner import main

    report = tmp_path / "report.json"
    cases = [
        {"external_id": "ru-1", "lang": "ru", "length_bin": "Q1", "seconds": 1.0,
         "error": None, **_case([(0, 4, "LOC")], [(0, 4, "MISC")])},
    ]  # fmt: skip
    report.write_text(json.dumps({"model": "m", "summary": {}, "cases": cases}), "utf-8")
    with respx.mock(assert_all_called=False) as mock:
        assert main(["--rescore", str(report)]) == 0
        assert not mock.calls
    data = json.loads(report.read_text("utf-8"))
    assert data["model"] == "m"
    assert data["summary"]["ru"]["all"]["f1"] == 0.0
    assert data["summary"]["ru"]["all"]["span_any_type"]["f1"] == 1.0


@pytest.mark.parametrize(
    ("text", "gold", "predicted", "normalised"),
    [
        # Gold keeps half of a quote pair: «Зенита »» vs model «Зенита».
        pytest.param("в составе « Зенита » .", (12, 20, "ORG"), (12, 18, "ORG"), 1.0, id="ru-quote"),
        pytest.param("Leave ( Get Out ) hit", (0, 17, "MISC"), (0, 17, "MISC"), 1.0, id="en-same"),
        pytest.param("в составе « Зенита » .", (12, 20, "ORG"), (12, 18, "LOC"), 0.0, id="type-still-counts"),
    ],
)  # fmt: skip
def test_normalised_score_strips_edge_punctuation_on_both_sides(
    text: str,
    gold: tuple[int, int, str],
    predicted: tuple[int, int, str],
    normalised: float,
) -> None:
    from scripts.benchmark_ner import score

    case = _case([gold], [predicted])
    case["text"] = text
    assert score([case])["edge_punctuation_normalised"]["f1"] == pytest.approx(normalised)


def test_rescore_against_human_consensus_keeps_original_report(tmp_path) -> None:
    from scripts.benchmark_ner import main

    report = tmp_path / "report.json"
    cases = [
        {"external_id": "ru-1", "lang": "ru", "length_bin": "Q1", "seconds": 1.0, "error": None,
         "text": "Анна в Туле.", **_case([(0, 4, "LOC")], [(0, 4, "PER")])},
        {"external_id": "ru-2", "lang": "ru", "length_bin": "Q1", "seconds": 1.0, "error": None,
         "text": "Иван.", **_case([(0, 4, "PER")], [(0, 4, "PER")])},
    ]  # fmt: skip
    original = json.dumps({"model": "m", "summary": {}, "cases": cases})
    report.write_text(original, "utf-8")
    consensus = tmp_path / "consensus.jsonl"
    # People fixed the automatic gold: «Анна» is a person. ru-2 was not checked.
    consensus.write_text(
        json.dumps({"external_id": "ru-1", "label": {"entities": [
            {"start": 0, "end": 4, "label": "PER"}]}}) + "\n",
        "utf-8",
    )  # fmt: skip
    output = tmp_path / "checked.json"
    args = ["--rescore", str(report), "--gold", str(consensus), "--output", str(output)]
    assert main(args) == 0
    assert report.read_text("utf-8") == original
    checked = json.loads(output.read_text("utf-8"))
    assert checked["gold_source"] == str(consensus)
    assert checked["summary"]["ru"]["all"]["n"] == 1
    assert checked["summary"]["ru"]["all"]["f1"] == 1.0


@respx.mock
def test_topic_benchmark_maps_gold_labels_and_scores_top_k(tmp_path, llm_env: None) -> None:
    from scripts.benchmark_topics import main as topics_main

    rows = [
        {"external_id": "en-1", "lang": "en", "text": "A new chip.", "gold": {"label": "science/technology"}},
        {"external_id": "en-2", "lang": "en", "text": "A cup final.", "gold": {"label": "sports"}},
        {"external_id": "en-3", "lang": "en", "text": "The Nile.", "gold": {"label": "geography"}},
    ]  # fmt: skip
    cases = tmp_path / "cases.jsonl"
    cases.write_text("\n".join(json.dumps(r) for r in rows), "utf-8")
    gold_map = tmp_path / "map.yaml"
    gold_map.write_text("science/technology: [science, technology]\nsports: [sport]\n", "utf-8")
    route = respx.post("http://llm.test/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(c)}}]})
            for c in ({"labels": ["technology", "business"]}, {"labels": ["culture", "sport"]})
        ]
    )
    output = tmp_path / "out.json"
    args = [str(cases), "--project", "project/news.yaml", "--gold-map", str(gold_map)]
    assert topics_main([*args, "--output", str(output)]) == 0
    assert route.call_count == 2  # «geography» has no counterpart and is skipped.
    summary = json.loads(output.read_text("utf-8"))["summary"]["en"]["all"]
    assert summary["top1_accuracy"] == 0.5 and summary["topk_hit_rate"] == 1.0
    assert summary["mean_suggestions"] == 2.0
    report = json.loads(output.read_text("utf-8"))["summary"]["en"]
    assert report["by_predicted_topic"] == {
        "culture": {"n": 1, "correct": 0, "precision": 0.0, "covered": False},
        "technology": {"n": 1, "correct": 1, "precision": 1.0, "covered": True},
    }
    assert report["by_gold_topic"]["sports"]["topk_hit_rate"] == 1.0
    # Recount a saved report without the model, e.g. after adding a new measure.
    saved = json.loads(output.read_text("utf-8"))
    saved["summary"] = {}
    output.write_text(json.dumps(saved), "utf-8")
    assert topics_main(["--rescore", str(output)]) == 0
    assert json.loads(output.read_text("utf-8"))["summary"]["en"]["all"]["top1_accuracy"] == 0.5
    assert route.call_count == 2
    bad_map = tmp_path / "bad.yaml"
    bad_map.write_text("sports: [Sports]\n", "utf-8")
    with pytest.raises(SystemExit):
        topics_main([str(cases), "--project", "project/news.yaml", "--gold-map", str(bad_map),
                     "--output", str(tmp_path / "x.json")])  # fmt: skip


def test_ner_detailed_types_are_reduced_to_flat_gold_groups() -> None:
    from scripts.benchmark_ner import score

    flat = score(
        [_case([(0, 4, "PER"), (10, 16, "ORG")], [(0, 4, "PER.artist"), (10, 16, "LOC.city")])]
    )
    assert (flat["tp"], flat["fp"], flat["fn"]) == (1, 1, 1)
    assert "group_level" not in flat and "type_accuracy" not in flat


def test_ner_detailed_gold_adds_group_level_and_type_accuracy() -> None:
    from scripts.benchmark_ner import score

    result = score(
        [
            _case(
                [(0, 4, "PER.artist"), (10, 16, "ORG.company"), (20, 25, "LOC.city")],
                [(0, 4, "PER.other"), (10, 16, "ORG.company"), (30, 35, "LOC.city")],
            )
        ]
    )
    assert result["tp"] == 1  # Only ORG.company matches exactly.
    assert result["group_level"]["recall"] == pytest.approx(2 / 3)
    assert result["type_accuracy"] == {"spans_with_right_edges": 2, "exact_type": 1, "rate": 0.5}


def test_ner_reports_scores_for_each_label() -> None:
    from scripts.benchmark_ner import by_label

    result = by_label(
        [_case([(0, 4, "PER"), (10, 16, "ORG")], [(0, 4, "PER.artist"), (10, 16, "LOC.city")])]
    )
    assert result["PER"] == {
        "gold": 1,
        "predicted": 1,
        "tp": 1,
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
    }
    assert result["ORG"]["recall"] == 0.0 and result["LOC"]["precision"] == 0.0
