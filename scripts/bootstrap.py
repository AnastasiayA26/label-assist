"""Create missing working project definitions without importing texts or demo data."""

import logging
import os
from pathlib import Path

from annotator.config import load_project
from annotator.db import Store
from annotator.logging_config import configure_logging

LOG = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]


def initialize_projects(store: Store, root: Path = ROOT) -> list[str]:
    """Create empty configured projects; leave every existing project and row untouched."""
    configs = [load_project(root / "project" / f"{name}.yaml") for name in ("news", "ner")]
    existing = {project["project_id"] for project in store.list_projects()}
    created = []
    for config in configs:
        if config.project_id in existing:
            continue
        store.init_project(config)
        existing.add(config.project_id)
        created.append(config.project_id)
    return created


if __name__ == "__main__":
    configure_logging()
    store = Store(os.environ.get("LABEL_DB", "data/annotations.sqlite3"))
    LOG.info(
        "Working projects ready",
        extra={"event": "projects_initialized", "created_projects": initialize_projects(store)},
    )
