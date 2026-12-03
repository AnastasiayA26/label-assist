"""Project schemas and validation of classification and named-entity annotations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    ValidationInfo,
    field_validator,
)


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
    name: str = Field(min_length=1, max_length=200)
    task: Literal["classification", "ner"]
    labels: list[str] = Field(min_length=1)
    instruction: str = Field(min_length=1)
    prompt_version: str = Field(default="v1", min_length=1)
    seed: int = 42
    demo: bool = False

    def definition(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @field_validator("labels")
    @classmethod
    def check_labels(cls, labels: list[str], info: ValidationInfo) -> list[str]:
        if any(not label.strip() or label != label.strip() for label in labels):
            raise ValueError(
                "Labels must be nonempty and have no surrounding whitespace"
            )
        if len(set(labels)) != len(labels):
            raise ValueError("Labels must be unique")
        if info.data.get("task") == "ner" and "O" in labels:
            raise ValueError(
                "O is reserved for the outside tag; use entity labels such as PER"
            )
        return labels


class ClassificationLabel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    label: str


class Entity(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    start: StrictInt
    end: StrictInt
    label: str


class NERLabel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    entities: list[Entity]


def load_project(path: str | Path) -> ProjectConfig:
    with Path(path).open(encoding="utf-8") as handle:
        return ProjectConfig.model_validate(yaml.safe_load(handle))


def validate_label(
    config: ProjectConfig, text: str, payload: dict[str, Any]
) -> dict[str, Any]:
    if config.task == "classification":
        label = ClassificationLabel.model_validate(payload)
        if label.label not in config.labels:
            raise ValueError(f"Unknown label: {label.label}")
        return label.model_dump()
    ner_label = NERLabel.model_validate(payload)
    entities = sorted(ner_label.entities, key=lambda e: (e.start, e.end, e.label))
    previous_end = 0
    for entity in entities:
        if entity.label not in config.labels:
            raise ValueError(f"Unknown entity type: {entity.label}")
        if not 0 <= entity.start < entity.end <= len(text):
            raise ValueError(
                "Entity offsets must satisfy 0 <= start < end <= len(text)"
            )
        if entity.start < previous_end:
            raise ValueError("Overlapping entities are not supported")
        if text[entity.start].isspace() or text[entity.end - 1].isspace():
            raise ValueError(
                "Entity boundaries must not include leading/trailing whitespace"
            )
        previous_end = entity.end
    return {"entities": [e.model_dump() for e in entities]}
