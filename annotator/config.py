"""Validated project definitions, environment-driven LLM settings, and a single label contract."""

from __future__ import annotations

import os
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    ValidationInfo,
    field_validator,
    model_validator,
)


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
    name: str = Field(min_length=1, max_length=200)
    task: Literal["classification", "ner"]
    labels: list[str] = Field(min_length=1)
    instruction: str = Field(min_length=1)
    model_instruction: str = ""
    prompt_version: str = Field(default="v1", min_length=1)
    model_id: str = ""  # Historical metadata for previously saved annotations.
    model_revision: str = "main"
    model_backend: Literal["transformers", "llama_cpp"] = "transformers"
    model_file: str | None = None
    model_context: int = Field(default=4096, ge=512, le=8192)
    seed: int = 42
    demo: bool = False
    # Human-readable captions; the label IDs stay stable in storage and exports.
    label_names: dict[str, str] = Field(default_factory=dict)
    # NER labels written GROUP.type (ORG.company) form a two-level schema; captions per group.
    group_names: dict[str, str] = Field(default_factory=dict)
    # Classification: how many ranked topics the model suggests (1 keeps the benchmark prompt).
    suggestions: int = Field(default=1, ge=1, le=5)
    # Annotators and arbitrators may add labels; they are stored per project in the database.
    allow_custom_labels: bool = False

    @property
    def hierarchical(self) -> bool:
        # Legacy flat schemas may contain dots. Infer groups only from a consistent
        # GROUP.type schema, or from the explicit group captions of a new schema.
        return self.task == "ner" and (
            bool(self.group_names) or all(_GROUPED_LABEL.fullmatch(label) for label in self.labels)
        )

    @property
    def groups(self) -> list[str]:
        """Top-level groups of a GROUP.type schema in first-seen order; empty for flat labels."""
        if not self.hierarchical:
            return []
        return list(dict.fromkeys(label_group(label) or label for label in self.labels))

    def caption(self, label: str) -> str:
        return self.label_names.get(label, label)

    def group_caption(self, group: str) -> str:
        return self.group_names.get(group, group)

    def new_label(self, name: str, group: str | None = None) -> tuple[str, str]:
        """Validate an annotator's new label and return (label ID, caption)."""
        caption = " ".join(str(name).split())
        if not _CUSTOM_NAME.fullmatch(caption):
            raise ValueError(
                "Название метки: 2–60 символов — буквы, цифры, пробел, дефис, точка или «/»"
            )
        slug = caption.casefold().replace(" ", "_")
        if self.task == "ner":
            # Keep custom IDs from introducing hierarchy separators into a flat schema.
            slug = slug.replace(".", "_")
        if self.hierarchical:
            if group not in self.groups:
                raise ValueError(f"Выберите группу: {', '.join(self.groups)}")
            label = f"{group}.{slug}"
        else:
            label = slug
        taken = {existing.casefold() for existing in self.labels} | {
            self.caption(existing).casefold() for existing in self.labels
        }
        if label.casefold() in taken or caption.casefold() in taken:
            raise ValueError(f"Метка «{caption}» уже есть в проекте")
        if self.task == "ner" and label == "O":
            raise ValueError("O is reserved for the outside tag")
        return label, caption

    def definition(self) -> dict[str, Any]:
        """Fields that define the annotation project with HTTP inference."""
        return self.model_dump(
            mode="json",
            exclude={"model_id", "model_revision", "model_backend", "model_file", "model_context"},
        )

    @field_validator("model_file")
    @classmethod
    def check_model_file(cls, filename):
        if filename is None:
            return None
        posix = PurePosixPath(filename)
        windows = PureWindowsPath(filename)
        if (
            not filename.strip()
            or "\x00" in filename
            or posix.is_absolute()
            or windows.is_absolute()
            or windows.drive
            or ".." in posix.parts
            or ".." in windows.parts
            or filename in {".", "./"}
        ):
            raise ValueError(
                "model_file must be a relative repository file path without parent traversal"
            )
        return filename

    @model_validator(mode="after")
    def check_backend_file(self):
        if self.model_backend == "llama_cpp" and self.model_file is None:
            raise ValueError("model_file is required when model_backend is llama_cpp")
        return self

    @model_validator(mode="after")
    def check_label_schema(self):
        if unknown := set(self.label_names) - set(self.labels):
            raise ValueError(f"label_names refers to unknown labels: {sorted(unknown)[:5]}")
        if self.suggestions > 1 and self.task != "classification":
            raise ValueError("suggestions > 1 is supported only for classification")
        if self.hierarchical:
            if bad := [label for label in self.labels if not _GROUPED_LABEL.fullmatch(label)]:
                raise ValueError(
                    f"Grouped NER labels must all look like GROUP.type (ORG.company): {bad[:5]}"
                )
            if unknown := set(self.group_names) - set(self.groups):
                raise ValueError(f"group_names refers to unknown groups: {sorted(unknown)}")
        elif self.group_names:
            raise ValueError("group_names needs NER labels written as GROUP.type")
        return self

    @field_validator("labels")
    @classmethod
    def check_labels(cls, labels: list[str], info: ValidationInfo) -> list[str]:
        if any(not label.strip() or label != label.strip() for label in labels):
            raise ValueError("Labels must be nonempty and have no surrounding whitespace")
        if len(set(labels)) != len(labels):
            raise ValueError("Labels must be unique")
        if info.data.get("task") == "ner" and "O" in labels:
            raise ValueError("O is reserved for the outside tag; use entity labels such as PER")
        return labels


_GROUPED_LABEL = re.compile(r"[A-Z][A-Z0-9_]*\.[^\s.][^\s]*")
_CUSTOM_NAME = re.compile(r"[\w][\w .\-/]{0,58}[\w.]", flags=re.UNICODE)


def label_group(label: str) -> str | None:
    """GROUP for a GROUP.type label (ORG.company -> ORG); None for a flat label."""
    group, dot, _ = label.partition(".")
    return group if dot else None


class LLMSettings(BaseModel):
    """OpenAI-compatible HTTP endpoint settings loaded from environment variables."""

    model_config = ConfigDict(extra="forbid")
    base_url: str = Field(min_length=1)
    api_key: str = ""
    model: str = Field(min_length=1)
    timeout_seconds: float = Field(default=120.0, gt=0)
    max_tokens: int = Field(default=1024, gt=0)
    json_mode: bool = True

    @field_validator("base_url")
    @classmethod
    def check_base_url(cls, value: str) -> str:
        stripped = value.strip().rstrip("/")
        if not stripped.startswith(("http://", "https://")):
            raise ValueError("OPENAI_BASE_URL must start with http:// or https://")
        return stripped


def load_llm_settings() -> LLMSettings:
    """Read OpenAI-compatible server URL and model identifier from environment variables."""
    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("LLM_BASE_URL") or ""
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY") or ""
    model = os.getenv("OPENAI_MODEL") or os.getenv("LLM_MODEL") or ""
    if not base_url or not model:
        raise ValueError(
            "Set OPENAI_BASE_URL (including /v1) and OPENAI_MODEL before running prelabel"
        )
    timeout_raw = os.getenv("LLM_TIMEOUT_SECONDS", "120")
    max_tokens_raw = os.getenv("LLM_MAX_TOKENS", "1024")
    json_mode_raw = os.getenv("LLM_JSON_MODE", "1").strip().lower()
    return LLMSettings(
        base_url=base_url,
        api_key=api_key,
        model=model.strip(),
        timeout_seconds=float(timeout_raw),
        max_tokens=int(max_tokens_raw),
        json_mode=json_mode_raw not in {"0", "false", "no"},
    )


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


def validate_label(config: ProjectConfig, text: str, payload: dict[str, Any]) -> dict[str, Any]:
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
            raise ValueError("Entity offsets must satisfy 0 <= start < end <= len(text)")
        if entity.start < previous_end:
            raise ValueError("Overlapping entities are not supported")
        if text[entity.start].isspace() or text[entity.end - 1].isspace():
            raise ValueError("Entity boundaries must not include leading/trailing whitespace")
        previous_end = entity.end
    return {"entities": [e.model_dump() for e in entities]}
