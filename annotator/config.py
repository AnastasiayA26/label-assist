"""Validated project definitions, environment-driven LLM settings, and a single label contract."""

from __future__ import annotations

import os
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
