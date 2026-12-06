import unittest
from pathlib import Path

from annotator.config import load_project, validate_label

ROOT = Path(__file__).resolve().parents[1]


class LabelContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.news = load_project(ROOT / "project/news.yaml")
        cls.ner = load_project(ROOT / "project/ner.yaml")

    def test_allowed_topic(self):
        text = "Сборная России выиграла финал по хоккею."
        self.assertEqual(validate_label(self.news, text, {"label": "sport"}), {"label": "sport"})

    def test_rejects_unknown_topic_and_unexpected_fields(self):
        for payload in [{"label": "Sports"}, {"label": "sport", "score": 1.0}]:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                validate_label(self.news, "Матч закончился.", payload)

    def test_ner_sorts_unicode_spans_by_position(self):
        text = "Анна работает в Яндексе в Москве."
        places = {"start": 26, "end": 32, "label": "LOC.city"}
        name = {"start": 0, "end": 4, "label": "PER.other"}
        company = {"start": 16, "end": 23, "label": "ORG.company"}
        result = validate_label(self.ner, text, {"entities": [places, name, company]})
        self.assertEqual(result["entities"], [name, company, places])
        self.assertEqual(
            [text[e["start"] : e["end"]] for e in result["entities"]],
            ["Анна", "Яндексе", "Москве"],
        )

    def test_empty_ner_annotation(self):
        self.assertEqual(
            validate_label(self.ner, "Идёт дождь.", {"entities": []}), {"entities": []}
        )

    def test_rejects_invalid_offsets_types_and_boundaries(self):
        text = "Анна пришла."
        for start, end, kind in [
            (-1, 4, "PER.other"),
            (0, 0, "PER.other"),
            (0, len(text) + 1, "PER.other"),
            (True, 4, "PER.other"),
            (0, 5, "PER.other"),
            (4, 7, "PER.other"),
            (0, 4, "PERSON"),
            (0, 4, "PER"),  # A group alone is not a detailed type.
        ]:
            with (
                self.subTest(start=start, end=end, kind=kind),
                self.assertRaises(ValueError),
            ):
                validate_label(
                    self.ner,
                    text,
                    {"entities": [{"start": start, "end": end, "label": kind}]},
                )

    def test_rejects_overlapping_entities(self):
        payload = {
            "entities": [
                {"start": 0, "end": 4, "label": "PER.other"},
                {"start": 1, "end": 4, "label": "ORG.company"},
            ]
        }
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            validate_label(self.ner, "Анна", payload)


if __name__ == "__main__":
    unittest.main()
