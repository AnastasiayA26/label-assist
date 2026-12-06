"""SQLite persistence; all reservation and annotation decisions are transactional."""

from __future__ import annotations

import json
import logging
import math
import random
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

from .config import ProjectConfig, validate_label

LOG = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS project (
    project_id TEXT PRIMARY KEY, config_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS item (
    id INTEGER PRIMARY KEY, project_id TEXT NOT NULL REFERENCES project(project_id),
    text TEXT NOT NULL, text_hash TEXT NOT NULL, external_id TEXT, gold_json TEXT,
    condition TEXT NOT NULL CHECK(condition IN ('with_hint','without_hint')),
    created_at TEXT NOT NULL, UNIQUE(project_id,text_hash)
);
CREATE TABLE IF NOT EXISTS assignment (
    id INTEGER PRIMARY KEY, item_id INTEGER NOT NULL REFERENCES item(id),
    annotator TEXT NOT NULL, assigned_at TEXT NOT NULL, completed_at TEXT,
    UNIQUE(item_id,annotator)
);
CREATE TABLE IF NOT EXISTS annotation (
    id INTEGER PRIMARY KEY, item_id INTEGER NOT NULL REFERENCES item(id),
    annotator TEXT NOT NULL, label_json TEXT NOT NULL,
    source TEXT NOT NULL CHECK(source IN ('human','model')), created_at TEXT NOT NULL,
    duration_seconds REAL, hint_shown INTEGER NOT NULL DEFAULT 0,
    hint_accepted INTEGER, model_id TEXT, prompt_version TEXT,
    uncertainty REAL NOT NULL DEFAULT 0, hint_snapshot_json TEXT,
    UNIQUE(item_id,annotator,source)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_model_per_item ON annotation(item_id) WHERE source='model';
CREATE INDEX IF NOT EXISTS item_project ON item(project_id,id);
CREATE INDEX IF NOT EXISTS assignment_annotator ON assignment(annotator,completed_at);
CREATE INDEX IF NOT EXISTS annotation_item ON annotation(item_id,source);
CREATE TABLE IF NOT EXISTS adjudication (
    item_id INTEGER PRIMARY KEY REFERENCES item(id), arbitrator TEXT NOT NULL,
    label_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS project_label (
    project_id TEXT NOT NULL REFERENCES project(project_id), label TEXT NOT NULL,
    name TEXT NOT NULL, created_by TEXT NOT NULL, created_at TEXT NOT NULL,
    PRIMARY KEY(project_id,label)
);
CREATE TABLE IF NOT EXISTS model_cache (
    cache_key TEXT PRIMARY KEY, payload_json TEXT NOT NULL, created_at TEXT NOT NULL
);
"""


def now() -> str:
    return datetime.now(UTC).isoformat()


def encode(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def user_name(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > 100:
        raise ValueError("Annotator name must contain 1–100 characters")
    value = value.strip()
    if value.casefold() in {"model", "arbitrator"}:
        raise ValueError("This name is reserved; choose your own name")
    return value


def _project_config(conn: sqlite3.Connection, project_id: str) -> ProjectConfig:
    row = conn.execute(
        "SELECT config_json FROM project WHERE project_id=?", (project_id,)
    ).fetchone()
    if row is None:
        raise ValueError(f"Unknown project: {project_id}")
    config = ProjectConfig.model_validate_json(row[0])
    added = conn.execute(
        "SELECT label,name FROM project_label WHERE project_id=? ORDER BY rowid", (project_id,)
    ).fetchall()
    if not added:
        return config
    return ProjectConfig.model_validate(
        {
            **config.model_dump(),
            "labels": [*config.labels, *(r[0] for r in added)],
            "label_names": {**config.label_names, **{r[0]: r[1] for r in added}},
        }
    )


def validate_alternatives(
    config: ProjectConfig, label: dict[str, Any], alternatives: list[Any]
) -> list[str]:
    """Other ranked topics of a classification suggestion: known, distinct, not the main one."""
    if not alternatives:
        return []
    if config.task != "classification":
        raise ValueError("Alternatives are stored only for classification suggestions")
    if not all(isinstance(a, str) and a in config.labels for a in alternatives):
        raise ValueError("Alternatives must be labels of the project")
    ranked = list(dict.fromkeys(a for a in alternatives if a != label.get("label")))
    return ranked[: config.suggestions - 1]


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = str(Path(path).expanduser().resolve())
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)
            columns = {row[1] for row in conn.execute("PRAGMA table_info(annotation)")}
            if "alternatives_json" not in columns:
                # Older databases: ranked alternative topics of a model suggestion.
                conn.execute("ALTER TABLE annotation ADD COLUMN alternatives_json TEXT")

    def connect(self) -> sqlite3.Connection:
        # URI support lets the demo loader ATTACH its immutable, read-only snapshot.
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None, uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with closing(self.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.rollback()
                raise
            else:
                conn.commit()

    def init_project(self, config: ProjectConfig | dict[str, Any]) -> None:
        validated = ProjectConfig.model_validate(config)
        value = encode(validated.model_dump())
        with self.transaction() as conn:
            old = conn.execute(
                "SELECT config_json FROM project WHERE project_id=?", (validated.project_id,)
            ).fetchone()
            if (
                old
                and ProjectConfig.model_validate_json(old[0]).definition() != validated.definition()
            ):
                exists = conn.execute(
                    "SELECT 1 FROM item WHERE project_id=? LIMIT 1", (validated.project_id,)
                ).fetchone()
                if exists:
                    raise ValueError(
                        "Project already contains data; create a new project ID to change its definition"
                    )
                conn.execute(
                    "UPDATE project SET config_json=? WHERE project_id=?",
                    (value, validated.project_id),
                )
            elif not old:
                conn.execute(
                    "INSERT INTO project VALUES(?,?,?)", (validated.project_id, value, now())
                )
        LOG.info(
            "Initialized project",
            extra={
                "event": "project_init",
                "project_id": validated.project_id,
                "task": validated.task,
            },
        )

    def get_project(self, project_id: str) -> ProjectConfig:
        """Project definition plus labels that annotators added during the work."""
        with closing(self.connect()) as conn:
            return _project_config(conn, project_id)

    def add_label(self, project_id: str, name: str, author: str, group: str | None = None) -> str:
        """Add an annotator's label to a project that allows it; return the new label ID."""
        author = user_name(author)
        with self.transaction() as conn:
            config = _project_config(conn, project_id)
            if not config.allow_custom_labels:
                raise ValueError("В этом проекте нельзя добавлять свои метки")
            label, caption = config.new_label(name, group)
            conn.execute(
                "INSERT INTO project_label VALUES(?,?,?,?,?)",
                (project_id, label, caption, author, now()),
            )
        LOG.info(
            "Added custom label",
            extra={"event": "label_added", "project_id": project_id, "label": label},
        )
        return label

    def custom_labels(self, project_id: str) -> list[dict[str, str]]:
        with closing(self.connect()) as conn:
            return [
                dict(row)
                for row in conn.execute(
                    "SELECT label,name,created_by,created_at FROM project_label WHERE project_id=? ORDER BY rowid",
                    (project_id,),
                )
            ]

    def list_projects(self) -> list[dict[str, Any]]:
        with closing(self.connect()) as conn:
            rows = conn.execute("SELECT config_json FROM project ORDER BY project_id").fetchall()
        projects = []
        for row in rows:
            config = json.loads(row[0])
            projects.append(
                {
                    **{key: config[key] for key in ("project_id", "name", "task")},
                    "demo": bool(config.get("demo", False)),
                }
            )
        return projects

    def import_items(
        self, project_id: str, records: list[dict[str, Any]], experiment: bool = False
    ) -> int:
        config = self.get_project(project_id)
        validated: list[tuple[str, str, str | None, str | None]] = []
        seen: set[str] = set()
        for record in records:
            if not isinstance(record, dict):
                raise ValueError("Every imported item must be an object with a text field")  # noqa: TRY004 - public input-validation error
            text = record.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Every imported item must have a nonempty text string")
            text_hash = sha256(text.encode()).hexdigest()
            gold = record.get("gold")
            gold_json = encode(validate_label(config, text, gold)) if gold is not None else None
            external_id = record.get("external_id", record.get("id"))
            ext_str = str(external_id) if external_id is not None else None
            if text_hash not in seen:
                validated.append((text, text_hash, ext_str, gold_json))
                seen.add(text_hash)
        with self.transaction() as conn:
            existing = {
                r[0]
                for r in conn.execute(
                    "SELECT text_hash FROM item WHERE project_id=?", (project_id,)
                )
            }
            validated = [row for row in validated if row[1] not in existing]
            groups = ["with_hint"] * len(validated)
            if experiment:
                # Randomization happens once at import, before labels/model uncertainty are seen.
                balance = dict(
                    conn.execute(
                        "SELECT condition,COUNT(*) FROM item WHERE project_id=? GROUP BY condition",
                        (project_id,),
                    ).fetchall()
                )
                order = list(range(len(validated)))
                random.Random(config.seed + len(existing)).shuffle(order)
                for idx in order:
                    condition = (
                        "with_hint"
                        if balance.get("with_hint", 0) <= balance.get("without_hint", 0)
                        else "without_hint"
                    )
                    groups[idx] = condition
                    balance[condition] = balance.get(condition, 0) + 1
            for row, condition in zip(validated, groups):
                conn.execute(
                    "INSERT INTO item(project_id,text,text_hash,external_id,gold_json,condition,created_at) VALUES(?,?,?,?,?,?,?)",
                    (project_id, *row, condition, now()),
                )
        LOG.info(
            "Imported items",
            extra={
                "event": "items_imported",
                "project_id": project_id,
                "count": len(validated),
                "experiment": experiment,
            },
        )
        return len(validated)

    def claim_next(
        self, project_id: str, annotator: str, active: bool = False
    ) -> dict[str, Any] | None:
        annotator = user_name(annotator)
        self.get_project(project_id)
        with self.transaction() as conn:
            row = conn.execute(
                """SELECT i.id,i.text,i.condition,a.id assignment_id FROM assignment a
                JOIN item i ON i.id=a.item_id WHERE i.project_id=? AND a.annotator=?
                AND a.completed_at IS NULL ORDER BY a.id LIMIT 1""",
                (project_id, annotator),
            ).fetchone()
            if row:
                return dict(row)
            order = "COALESCE(m.uncertainty,0) DESC,i.id" if active else "i.id"
            row = conn.execute(
                f"""SELECT i.id,i.text,i.condition FROM item i
                LEFT JOIN annotation m ON m.item_id=i.id AND m.source='model'
                WHERE i.project_id=?
                AND NOT EXISTS(SELECT 1 FROM assignment a WHERE a.item_id=i.id AND a.annotator=?)
                AND (SELECT COUNT(*) FROM assignment a WHERE a.item_id=i.id)<2
                ORDER BY {order} LIMIT 1""",
                (project_id, annotator),
            ).fetchone()
            if row is None:
                return None
            cursor = conn.execute(
                "INSERT INTO assignment(item_id,annotator,assigned_at) VALUES(?,?,?)",
                (row["id"], annotator, now()),
            )
            return {**dict(row), "assignment_id": cursor.lastrowid}

    def get_hint(self, item_id: int) -> dict[str, Any] | None:
        with closing(self.connect()) as conn:
            row = conn.execute(
                """SELECT a.label_json,a.model_id,a.prompt_version,a.uncertainty,a.alternatives_json FROM annotation a
                JOIN item i ON i.id=a.item_id WHERE i.id=? AND a.source='model' AND i.condition='with_hint'""",
                (item_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "label": json.loads(row["label_json"]),
            "model_id": row["model_id"],
            "prompt_version": row["prompt_version"],
            "uncertainty": row["uncertainty"],
            "alternatives": json.loads(row["alternatives_json"] or "[]"),
        }

    def save_annotation(
        self,
        item_id: int,
        annotator: str,
        label: dict[str, Any],
        duration_seconds: float | None,
        hint_shown: bool,
    ) -> None:
        annotator = user_name(annotator)
        if duration_seconds is not None and (
            isinstance(duration_seconds, bool)
            or not isinstance(duration_seconds, (int, float))
            or not math.isfinite(duration_seconds)
            or duration_seconds < 0
        ):
            raise ValueError("Duration must be finite and nonnegative")
        if not isinstance(hint_shown, bool):
            raise ValueError("hint_shown must be a boolean")  # noqa: TRY004 - public input-validation error
        with self.transaction() as conn:
            item = conn.execute("SELECT * FROM item WHERE id=?", (item_id,)).fetchone()
            if not item:
                raise ValueError("Unknown item")
            assignment = conn.execute(
                "SELECT * FROM assignment WHERE item_id=? AND annotator=?",
                (item_id, annotator),
            ).fetchone()
            if not assignment or assignment["completed_at"] is not None:
                raise ValueError(
                    "No pending assignment owned by this annotator (or it is already completed)"
                )
            config = _project_config(conn, item["project_id"])
            if duration_seconds is None and not config.demo:
                raise ValueError("A measured duration is required for a human annotation")
            value = encode(validate_label(config, item["text"], label))
            model = conn.execute(
                "SELECT label_json FROM annotation WHERE item_id=? AND source='model'", (item_id,)
            ).fetchone()
            if hint_shown and (item["condition"] != "with_hint" or model is None):
                raise ValueError(
                    "Cannot record a shown hint for a blind item or an item without a prediction"
                )
            snapshot = model[0] if hint_shown else None
            accepted = int(snapshot == value) if hint_shown else None
            conn.execute(
                """INSERT INTO annotation(item_id,annotator,label_json,source,created_at,duration_seconds,hint_shown,hint_accepted,hint_snapshot_json)
                VALUES(?,?,?,'human',?,?,?,?,?)""",
                (
                    item_id,
                    annotator,
                    value,
                    now(),
                    duration_seconds,
                    int(hint_shown),
                    accepted,
                    snapshot,
                ),
            )
            conn.execute(
                "UPDATE assignment SET completed_at=? WHERE id=?", (now(), assignment["id"])
            )
        LOG.info(
            "Saved human annotation",
            extra={
                "event": "human_annotation_saved",
                "item_id": item_id,
                "annotator": annotator,
                "hint_shown": hint_shown,
            },
        )

    def release_assignment(self, item_id: int, annotator: str) -> None:
        """Release only an unfinished reservation; completed labels remain immutable."""
        annotator = user_name(annotator)
        with self.transaction() as conn:
            conn.execute(
                "DELETE FROM assignment WHERE item_id=? AND annotator=? AND completed_at IS NULL",
                (item_id, annotator),
            )

    def stats(self, project_id: str) -> dict[str, int]:
        self.get_project(project_id)
        with closing(self.connect()) as conn:
            counts = {
                r[0]: r[1]
                for r in conn.execute(
                    "SELECT a.source,COUNT(*) FROM annotation a JOIN item i ON i.id=a.item_id WHERE i.project_id=? GROUP BY a.source",
                    (project_id,),
                )
            }
            return {
                "items": int(
                    conn.execute(
                        "SELECT COUNT(*) FROM item WHERE project_id=?", (project_id,)
                    ).fetchone()[0]
                ),
                "human_annotations": int(counts.get("human", 0)),
                "model_annotations": int(counts.get("model", 0)),
                "completed_items": int(
                    conn.execute(
                        "SELECT COUNT(*) FROM (SELECT i.id FROM item i JOIN annotation a ON a.item_id=i.id AND a.source='human' WHERE i.project_id=? GROUP BY i.id HAVING COUNT(*)=2)",
                        (project_id,),
                    ).fetchone()[0]
                ),
                "pending_assignments": int(
                    conn.execute(
                        "SELECT COUNT(*) FROM assignment a JOIN item i ON i.id=a.item_id WHERE i.project_id=? AND a.completed_at IS NULL",
                        (project_id,),
                    ).fetchone()[0]
                ),
                "adjudicated_items": int(
                    conn.execute(
                        "SELECT COUNT(*) FROM adjudication a JOIN item i ON i.id=a.item_id WHERE i.project_id=?",
                        (project_id,),
                    ).fetchone()[0]
                ),
            }

    def disagreements(self, project_id: str) -> list[dict[str, Any]]:
        self.get_project(project_id)
        result: list[dict[str, Any]] = []
        with closing(self.connect()) as conn:
            rows = conn.execute(
                """SELECT i.id,i.text FROM item i JOIN annotation a ON a.item_id=i.id AND a.source='human'
                WHERE i.project_id=? AND NOT EXISTS(SELECT 1 FROM adjudication d WHERE d.item_id=i.id)
                GROUP BY i.id HAVING COUNT(*)=2 AND COUNT(DISTINCT a.label_json)>1 ORDER BY i.id""",
                (project_id,),
            ).fetchall()
            for row in rows:
                anns = conn.execute(
                    "SELECT annotator,label_json FROM annotation WHERE item_id=? AND source='human' ORDER BY annotator",
                    (row["id"],),
                ).fetchall()
                result.append(
                    {
                        **dict(row),
                        "annotations": [
                            {"annotator": a[0], "label": json.loads(a[1])} for a in anns
                        ],
                    }
                )
        return result

    def adjudicate(self, item_id: int, arbitrator: str, label: dict[str, Any]) -> None:
        arbitrator = user_name(arbitrator)
        with self.transaction() as conn:
            item = conn.execute("SELECT * FROM item WHERE id=?", (item_id,)).fetchone()
            if not item:
                raise ValueError("Unknown item")
            anns = conn.execute(
                "SELECT label_json FROM annotation WHERE item_id=? AND source='human'", (item_id,)
            ).fetchall()
            if len(anns) != 2 or anns[0][0] == anns[1][0]:
                raise ValueError("Adjudication requires exactly two disagreeing human annotations")
            config = _project_config(conn, item["project_id"])
            value = encode(validate_label(config, item["text"], label))
            if conn.execute("SELECT 1 FROM adjudication WHERE item_id=?", (item_id,)).fetchone():
                raise ValueError("Item has already been adjudicated")
            conn.execute(
                "INSERT INTO adjudication VALUES(?,?,?,?)", (item_id, arbitrator, value, now())
            )
        LOG.info(
            "Saved adjudication",
            extra={"event": "adjudication_saved", "item_id": item_id, "arbitrator": arbitrator},
        )

    def pending_model_items(self, project_id: str) -> list[dict[str, Any]]:
        self.get_project(project_id)
        with closing(self.connect()) as conn:
            return [
                dict(r)
                for r in conn.execute(
                    """SELECT i.id,i.text,i.condition FROM item i WHERE i.project_id=?
                    AND NOT EXISTS(SELECT 1 FROM annotation a WHERE a.item_id=i.id AND a.source='model') ORDER BY i.id""",
                    (project_id,),
                )
            ]

    def save_model(
        self,
        item_id: int,
        label: dict[str, Any],
        model_id: str,
        prompt_version: str,
        uncertainty: float = 0.0,
        alternatives: list[str] | None = None,
    ) -> None:
        if (
            not isinstance(uncertainty, (int, float))
            or not math.isfinite(uncertainty)
            or not 0 <= uncertainty <= 1
        ):
            raise ValueError("Uncertainty must be finite and between zero and one")
        with self.transaction() as conn:
            item = conn.execute("SELECT * FROM item WHERE id=?", (item_id,)).fetchone()
            if not item:
                raise ValueError("Unknown item")
            config = _project_config(conn, item["project_id"])
            value = encode(validate_label(config, item["text"], label))
            ranked = validate_alternatives(config, label, alternatives or [])
            conn.execute(
                """INSERT OR IGNORE INTO annotation(item_id,annotator,label_json,source,created_at,model_id,prompt_version,uncertainty,alternatives_json)
                VALUES(?,'model',?,'model',?,?,?,?,?)""",
                (
                    item_id,
                    value,
                    now(),
                    model_id,
                    prompt_version,
                    float(uncertainty),
                    encode(ranked) if ranked else None,
                ),
            )

    def cache_get(self, key: str) -> dict[str, Any] | None:
        with closing(self.connect()) as conn:
            row = conn.execute(
                "SELECT payload_json FROM model_cache WHERE cache_key=?", (key,)
            ).fetchone()
        if not row:
            return None
        loaded = json.loads(row[0])
        return loaded if isinstance(loaded, dict) else None

    def cache_put(self, key: str, payload: dict[str, Any]) -> None:
        value = encode(payload)
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO model_cache VALUES(?,?,?) ON CONFLICT(cache_key) DO UPDATE SET payload_json=excluded.payload_json,created_at=excluded.created_at",
                (key, value, now()),
            )
