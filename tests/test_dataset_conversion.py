import pytest

from scripts.fetch_dataset import bio_to_spans, decode_tag, wikineural_tag_names

TAGS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]


def test_unicode_offsets_and_multi_token_entity():
    text, label = bio_to_spans(
        ["🙂", "Анна", "Каренина", "в", "Москве", "."], [0, 1, 2, 0, 5, 0], TAGS
    )
    assert text == "🙂 Анна Каренина в Москве ."
    assert label == {
        "entities": [
            {"start": 2, "end": 15, "label": "PER"},
            {"start": 18, "end": 24, "label": "LOC"},
        ]
    }
    assert text[label["entities"][0]["start"] : label["entities"][0]["end"]] == "Анна Каренина"


def test_adjacent_b_tags_are_distinct_entities():
    _, label = bio_to_spans(["Ann", "Bob"], ["B-PER", "B-PER"], TAGS)
    assert label == {
        "entities": [{"start": 0, "end": 3, "label": "PER"}, {"start": 4, "end": 7, "label": "PER"}]
    }


@pytest.mark.parametrize(
    "tokens,tags",
    [
        (["Ann"], [2]),
        (["Ann", "Ltd"], [1, 4]),
        (["Ann"], []),
        ([" Ann"], [1]),
        (["Ann"], [99]),
        (["Ann"], [True]),
    ],
)
def test_malformed_bio_is_rejected_without_changing_gold(tokens, tags):
    with pytest.raises(ValueError):
        bio_to_spans(tokens, tags, TAGS)


def test_negative_id_cannot_index_from_end():
    with pytest.raises(ValueError):
        decode_tag(-1, TAGS)


def test_no_entities_is_valid():
    assert bio_to_spans(["the", "cat"], [0, 0], TAGS) == ("the cat", {"entities": []})


def test_card_mapping_is_versioned_data_not_executable_code():
    assert wikineural_tag_names("Tags: {'O': 0, 'B-PER': 1, 'I-PER': 2}") == ["O", "B-PER", "I-PER"]
    with pytest.raises(ValueError):
        wikineural_tag_names("{'O': 0, 'B-PER': 4}")
    with pytest.raises(ValueError):
        wikineural_tag_names("{'O': 0, 'B-PER': __import__('os').getcwd()}")


def test_gold_check_sample_is_stratified_and_reproducible() -> None:
    import pytest

    from scripts.make_gold_check_sample import pick

    rows = [
        {"external_id": f"{lang}-{q}-{i}", "lang": lang, "length_bin": q, "text": "x"}
        for lang in ("en", "ru")
        for q in ("Q1", "Q2")
        for i in range(10)
    ]
    first = pick(rows, per_group=3, seed=42)
    assert [r["external_id"] for r in first] == [r["external_id"] for r in pick(rows[::-1], 3, 42)]
    groups = {(r["lang"], r["length_bin"]) for r in first}
    assert len(first) == 12 and len(groups) == 4
    with pytest.raises(ValueError, match="only 10"):
        pick(rows, per_group=11, seed=42)
