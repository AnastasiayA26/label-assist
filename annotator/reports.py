"""Agreement and experiment reports, without inventing missing observations."""

from __future__ import annotations

import json
import logging
import math
from collections import Counter, defaultdict
from contextlib import closing
from itertools import combinations
from statistics import mean, median
from typing import Any

from .config import ProjectConfig
from .db import Store
from .exporters import to_groups, tokens_and_tags

Observation = tuple[int, str, dict[str, Any], dict[str, Any]]


def group_agreement(observations: list[Observation]) -> dict[str, Any]:
    return agreement(
        "ner", [(i, text, to_groups(a), to_groups(b)) for i, text, a, b in observations]
    )


def label_usage(
    config: ProjectConfig, rows: list[tuple[str, dict[str, Any]]], custom: set[str]
) -> list[dict[str, Any]]:
    """How often each label was chosen, by source (human, model, adjudication), most used first."""
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for source, payload in rows:
        labels = (
            [payload["label"]]
            if "label" in payload
            else [entity["label"] for entity in payload["entities"]]
        )
        for label in labels:
            counts[label][source] += 1
    return [
        {
            "label": label,
            "name": config.caption(label),
            "human": by_source["human"],
            "model": by_source["model"],
            "adjudication": by_source["adjudication"],
            "custom": label in custom,
        }
        for label, by_source in sorted(
            counts.items(), key=lambda kv: (-kv[1]["human"] - kv[1]["adjudication"], kv[0])
        )
    ]


LOG = logging.getLogger(__name__)


def cohen_kappa(left: list[str], right: list[str]) -> dict[str, Any]:
    if len(left) != len(right):
        raise ValueError("Paired labels must have equal lengths")
    n = len(left)
    if not n:
        return {"n": 0, "agreement": None, "kappa": None, "reason": "No paired observations"}
    observed = sum(a == b for a, b in zip(left, right)) / n
    ca, cb = Counter(left), Counter(right)
    expected = sum(ca[k] * cb[k] for k in ca.keys() | cb.keys()) / (n * n)
    if math.isclose(expected, 1.0, abs_tol=1e-15):
        return {
            "n": n,
            "agreement": observed,
            "kappa": None,
            "reason": "Kappa is undefined: both marginals contain the same single label",
        }
    return {
        "n": n,
        "agreement": observed,
        "kappa": (observed - expected) / (1.0 - expected),
        "reason": None,
    }


def agreement(
    task: str, observations: list[tuple[int, str, dict[str, Any], dict[str, Any]]]
) -> dict[str, Any]:
    """An observation is (item_id, text, left_payload, right_payload)."""
    if task == "classification":
        return {
            "items": len(observations),
            **cohen_kappa(
                [o[2]["label"] for o in observations], [o[3]["label"] for o in observations]
            ),
        }
    left: list[str] = []
    right: list[str] = []
    true_positive = left_total = right_total = exact = 0
    for _, text, a, b in observations:
        ta = tokens_and_tags(text, a, (b,))
        tb = tokens_and_tags(text, b, (a,))
        assert [(t["start"], t["end"]) for t in ta] == [(t["start"], t["end"]) for t in tb]
        left.extend(t["tag"] for t in ta)
        right.extend(t["tag"] for t in tb)
        sa = {(e["start"], e["end"], e["label"]) for e in a["entities"]}
        sb = {(e["start"], e["end"], e["label"]) for e in b["entities"]}
        true_positive += len(sa & sb)
        left_total += len(sa)
        right_total += len(sb)
        exact += sa == sb
    denominator = left_total + right_total
    return {
        "items": len(observations),
        "token_bio": cohen_kappa(left, right),
        "span_f1": 2 * true_positive / denominator if denominator else None,
        "span_f1_reason": None if denominator else "No entities in either set",
        "matching_spans": true_positive,
        "left_spans": left_total,
        "right_spans": right_total,
        "exact_item_agreement": exact / len(observations) if observations else None,
    }


def build_report(store: Store, project_id: str) -> dict[str, Any]:
    config = store.get_project(project_id)
    with closing(store.connect()) as conn:
        items = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM item WHERE project_id=? ORDER BY id", (project_id,)
            )
        ]
        annotations = [
            dict(r)
            for r in conn.execute(
                "SELECT a.* FROM annotation a JOIN item i ON i.id=a.item_id WHERE i.project_id=? ORDER BY a.item_id,a.annotator",
                (project_id,),
            )
        ]
        adjudications = [
            json.loads(r[0])
            for r in conn.execute(
                "SELECT d.label_json FROM adjudication d JOIN item i ON i.id=d.item_id WHERE i.project_id=?",
                (project_id,),
            )
        ]
    by_item: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for a in annotations:
        a["label"] = json.loads(a["label_json"])
        by_item[a["item_id"]].append(a)
    human_pairs: dict[tuple[str, str], list[tuple[int, str, dict[str, Any], dict[str, Any]]]] = (
        defaultdict(list)
    )
    model_pairs: dict[str, list[tuple[int, str, dict[str, Any], dict[str, Any]]]] = defaultdict(
        list
    )
    gold_human: dict[str, list[tuple[int, str, dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    human_by_condition: dict[str, list[tuple[int, str, dict[str, Any], dict[str, Any]]]] = (
        defaultdict(list)
    )
    model_by_condition: dict[str, list[tuple[int, str, dict[str, Any], dict[str, Any]]]] = (
        defaultdict(list)
    )
    model_gold: list[tuple[int, str, dict[str, Any], dict[str, Any]]] = []
    pooled_humans: list[tuple[int, str, dict[str, Any], dict[str, Any]]] = []
    pooled_model: list[tuple[int, str, dict[str, Any], dict[str, Any]]] = []
    times: dict[str, list[float | None]] = defaultdict(list)
    times_user: dict[tuple[str, str], list[float | None]] = defaultdict(list)
    groups: dict[str, dict[str, int]] = {
        c: {"items": 0, "completed_items": 0, "human_annotations": 0}
        for c in ("with_hint", "without_hint")
    }
    shown = accepted = hint_group_without_hints = blind_group_with_hints = 0
    suggested = suggestion_hits = 0
    for item in items:
        condition = str(item["condition"])
        group = groups[condition]
        group["items"] += 1
        humans = [a for a in by_item[item["id"]] if a["source"] == "human"]
        models = [a for a in by_item[item["id"]] if a["source"] == "model"]
        group["human_annotations"] += len(humans)
        group["completed_items"] += int(len(humans) == 2)
        for a, b in combinations(humans, 2):
            row = (item["id"], item["text"], a["label"], b["label"])
            human_pairs[(a["annotator"], b["annotator"])].append(row)
            pooled_humans.append(row)
            human_by_condition[condition].append(row)
        for human in humans:
            times[condition].append(human["duration_seconds"])
            times_user[(human["annotator"], condition)].append(human["duration_seconds"])
            shown += int(bool(human["hint_shown"]))
            accepted += int(human["hint_accepted"] == 1)
            hint_group_without_hints += int(condition == "with_hint" and not human["hint_shown"])
            blind_group_with_hints += int(condition == "without_hint" and bool(human["hint_shown"]))
            if models and config.task == "classification":
                offered = [
                    models[0]["label"]["label"],
                    *json.loads(models[0].get("alternatives_json") or "[]"),
                ]
                suggested += 1
                suggestion_hits += int(human["label"]["label"] in offered)
            if models:
                row = (item["id"], item["text"], human["label"], models[0]["label"])
                model_pairs[human["annotator"]].append(row)
                pooled_model.append(row)
                model_by_condition[condition].append(row)
            if item["gold_json"]:
                gold_human[human["annotator"]].append(
                    (item["id"], item["text"], human["label"], json.loads(item["gold_json"]))
                )
        if models and item["gold_json"]:
            model_gold.append(
                (item["id"], item["text"], models[0]["label"], json.loads(item["gold_json"]))
            )

    def speed(values: list[float | None]) -> dict[str, Any]:
        measured = [value for value in values if value is not None]
        return {
            "annotations": len(values),
            "timed_annotations": len(measured),
            "mean_seconds": mean(measured) if measured else None,
            "median_seconds": median(measured) if measured else None,
            "total_seconds": sum(measured) if measured or not values else None,
        }

    warnings = [
        "Names are pseudonymous identities, not verified accounts. Agreement requires genuinely independent human annotators.",
        "Timing measures the annotation screen session and may include pauses; it is not a controlled causal estimate of model assistance.",
        "Pooled human/model metrics count each human annotation as one paired observation; the same item can appear twice.",
    ]
    if config.demo:
        warnings.insert(
            0,
            "Demonstration only: preloaded reviewer answers are synthetic test fixtures, not a real human experiment.",
        )
    if any(groups[c]["completed_items"] < 100 for c in groups):
        warnings.append(
            "Experiment incomplete: each condition needs at least 100 distinct items with two completed human annotations."
        )
    if hint_group_without_hints:
        warnings.append(
            f"{hint_group_without_hints} annotations assigned to with_hint were submitted without a shown hint; interpret the timing comparison cautiously."
        )
    if blind_group_with_hints:
        warnings.append(
            f"{blind_group_with_hints} control-group annotations record a shown hint; the experiment is not a valid with/without-hint comparison."
        )
    annotation_complete = all(g["completed_items"] >= 100 for g in groups.values())
    hint_exposure_valid = hint_group_without_hints == 0 and blind_group_with_hints == 0
    if config.task == "ner":
        warnings.append(
            "NER kappa uses BIO tags on Unicode word/punctuation tokens split at the union of paired entity boundaries. Outside tokens can dominate; inspect exact-span F1 too."
        )
    LOG.info(
        "Built agreement report",
        extra={"event": "report_built", "project_id": project_id, "items": len(items)},
    )
    usage_rows = [(a["source"], a["label"]) for a in annotations] + [
        ("adjudication", label) for label in adjudications
    ]
    custom = {row["label"] for row in store.custom_labels(project_id)}
    extra: dict[str, Any] = {}
    if config.hierarchical:
        warnings.append(
            "Group-level metrics map GROUP.type labels to their group (ORG.company -> ORG): they show agreement on what is a name and its kind, separately from the detailed type."
        )
        extra["group_level"] = {
            "human_human": group_agreement(pooled_humans),
            "human_model": group_agreement(pooled_model),
        }
    if config.task == "classification":
        extra["suggestion_hits"] = {
            "annotations": suggested,
            "hits": suggestion_hits,
            "rate": suggestion_hits / suggested if suggested else None,
            "definition": "Share of human labels equal to the model's main or alternative topic",
        }
    return {
        **extra,
        "label_usage": label_usage(config, usage_rows, custom),
        "custom_labels": store.custom_labels(project_id),
        "project_id": project_id,
        "task": config.task,
        "stats": store.stats(project_id),
        "demo": config.demo,
        "human_human": {
            "pooled": agreement(config.task, pooled_humans),
            "pairs": [
                {"annotators": list(names), **agreement(config.task, rows)}
                for names, rows in sorted(human_pairs.items())
            ],
            "by_condition": {c: agreement(config.task, human_by_condition[c]) for c in groups},
        },
        "human_model": {
            "pooled": agreement(config.task, pooled_model),
            "by_annotator": {
                name: agreement(config.task, rows) for name, rows in sorted(model_pairs.items())
            },
            "by_condition": {c: agreement(config.task, model_by_condition[c]) for c in groups},
        },
        "gold_quality": {
            "model": agreement(config.task, model_gold),
            "humans": {
                name: agreement(config.task, rows) for name, rows in sorted(gold_human.items())
            },
        },
        "hint_acceptance": {
            "shown": shown,
            "accepted": accepted,
            "rate": accepted / shown if shown else None,
            "definition": "Exact equality to the immutable model hint among human annotations that displayed it",
        },
        "speed": {
            "by_condition": {c: speed(times[c]) for c in groups},
            "by_annotator": [
                {"annotator": name, "condition": condition, **speed(values)}
                for (name, condition), values in sorted(times_user.items())
            ],
        },
        "experiment": {
            "target_items_per_condition": 100,
            "groups": groups,
            "annotation_complete": annotation_complete,
            "hint_exposure_valid": hint_exposure_valid,
            "with_hint_annotations_without_hint": hint_group_without_hints,
            "without_hint_annotations_with_hint": blind_group_with_hints,
            "complete": annotation_complete and hint_exposure_valid,
        },
        "warnings": warnings,
    }
