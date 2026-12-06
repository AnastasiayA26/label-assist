"""Interactive annotation workspace; run with ``streamlit run ui/app.py``.

Project hints run in a background worker. The single-text demo requests a hint
from the configured HTTP model and keeps the result in the current session.
"""

from __future__ import annotations

import inspect
import io
import itertools
import json
import logging
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import streamlit as st
import yaml
from annotated_text import annotated_text
from annotated_text import parameters as annotation_style

from annotator.config import (
    ProjectConfig,
    label_group,
    load_llm_settings,
    load_project,
    validate_label,
)
from annotator.db import Store
from annotator.documents import DOCUMENT_TYPES, read_document
from annotator.exporters import export_data, export_rows
from annotator.importers import parse_records, read_records
from annotator.logging_config import configure_logging
from annotator.prelabel import MAX_INPUT_CHARS, OpenAIChatClient, predict_suggestion
from annotator.reports import build_report

DEMO_PAGE = "Быстрое демо"
PAGES = {
    DEMO_PAGE: "один текст: подсказка модели → ваша проверка",
    "Разметка": "очередь текстов проекта для двух аннотаторов",
    "Разногласия": "арбитр выбирает итог, если два человека ответили по-разному",
    "Статистика": "",
    "Экспорт": "",
    "Предразметка": "модель заранее готовит подсказки для всех текстов проекта",
    "Проекты и данные": "создать проект и загрузить много текстов сразу",
}
# What each team page is for; shown under its title so nobody has to guess.
PAGE_GUIDES = {
    "Разметка": (
        "**Здесь команда размечает тексты проекта.** Тексты не вводятся вручную: они приходят "
        "из очереди выбранного проекта (загрузить свои тексты можно в «Проекты и данные»).\n\n"
        "1. Выберите проект и войдите под своим именем.\n"
        "2. Приложение выдаст следующий текст; проверьте подсказку модели и сохраните свой ответ.\n"
        "3. Каждый текст получают два разных человека. Их согласие считает «Статистика», "
        "а спорные тексты решает арбитр в «Разногласиях».\n\n"
        "Чтобы просто попробовать модель на своём тексте, откройте «Быстрое демо»."
    ),
    "Разногласия": (
        "**Здесь арбитр решает спорные тексты.** Каждый текст в «Разметке» независимо размечают "
        "два человека. Если их ответы разошлись, текст попадает сюда: арбитр видит оба ответа "
        "и подсказку модели (только для справки, модель не голосует) и сохраняет итоговую метку. "
        "Исходные ответы остаются в базе.\n\n"
        "Входить не нужно: имя арбитра спрашивается при сохранении. Готовые примеры споров — "
        "в демо-проектах (рядом с названием проекта указано число спорных текстов)."
    ),
    "Предразметка": (
        "**Здесь модель размечает весь проект заранее.** Это не замена людям: модель "
        "один раз проходит по всем новым текстам и сохраняет подсказки. Потом в «Разметке» "
        "подсказка появляется сразу, без ожидания модели. Нужна после загрузки большой пачки "
        "текстов; для учебных текстов подсказки уже готовы."
    ),
    "Проекты и данные": (
        "**Здесь настраивают проекты.** Проект — это одна задача (тема текста или имена в "
        "тексте), её список меток и очередь текстов. Здесь можно создать новый проект из YAML, "
        "загрузить сразу много текстов (JSONL, CSV, TXT, Word, PDF) с эталонными ответами "
        "и запустить контрольную группу без подсказок. Для обычной разметки этот раздел не нужен: "
        "пара текстов добавляется прямо в «Разметке»."
    ),
}
COLORS = ["#e0e7ff", "#dcfce7", "#fef3c7", "#ffe4e6", "#cffafe", "#f3e8ff"]
annotation_style.LABEL_OPACITY = 0.85
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
SAMPLE_FILES = [
    (Path(__file__).resolve().parents[1] / "data/examples/files" / name, about)
    for name, about in (
        ("news-ru.txt", "новость о хоккее, TXT"),
        ("letter-ru.docx", "письмо с именами и организациями, Word"),
        ("report-ru.pdf", "новость о городском бюджете, PDF"),
        ("science-en.pdf", "English science news, PDF"),
    )
]
ROOT = Path(__file__).resolve().parents[1]
NEWS20_COMPARISON = ROOT / "data/examples/news20/comparison.csv"
# Russian explanations of the label codes used by the bundled projects.
LABEL_HELP = {
    "World": "мир и политика",
    "Sports": "спорт",
    "Business": "экономика и бизнес",
    "Sci/Tech": "наука и технологии",
    "PER": "человек",
    "ORG": "организация",
    "LOC": "место",
    "MISC": "другое имя собственное",
    "science/technology": "наука и технологии",
    "travel": "путешествия",
    "politics": "политика",
    "sports": "спорт",
    "health": "здоровье",
    "entertainment": "развлечения",
    "geography": "география",
}
FRAGMENT, TYPE, OCCURRENCE = "Фрагмент текста", "Тип", "№ вхождения"
TASK_CLASSIFICATION = "Тема текста (классификация)"
TASK_NER = "Имена, организации, места (NER)"
SHORT_EXAMPLES = {
    "news": {
        "Короткая новость": "Сборная России по хоккею выиграла финал чемпионата мира в овертайме.",
        "Short news": "Shares of the chip maker jumped after record quarterly sales.",
    },
    "ner": {
        "Короткая фраза": "Анна Белова из фонда «Тихая полка» приедет в Казань в понедельник.",
        "Short sentence": "Alice joined Google in London.",
    },
}
OWN_TEXT = "Свой текст"


# Demo events go to the JSON log with lengths and counts only, never the text itself.
LOG = logging.getLogger("ui.demo")
DEMO_STATS = {"hints": 0, "failed": 0, "seconds": [], "accepted": 0, "corrected": 0, "manual": 0}
OTHER_TOPIC = "__other__"
# Up to this many labels are shown as radio buttons; longer lists use a searchable dropdown.
RADIO_LIMIT = 6


def label_caption(label: str, config: ProjectConfig | None = None) -> str:
    """Russian caption of a label: from the project's label_names or the built-in list."""
    if config is not None and label in config.label_names:
        caption = config.label_names[label]
        group = label_group(label) if config.hierarchical else None
        return f"{group} · {caption}" if group else caption
    help_text = LABEL_HELP.get(label)
    return f"{label} — {help_text}" if help_text else label


def short_caption(label: str, config: ProjectConfig) -> str:
    """Caption without the group prefix, for highlighted text."""
    return config.label_names.get(label) or LABEL_HELP.get(label) or label


def label_color(label: str, config: ProjectConfig) -> str:
    """Detailed types share the colour of their group, so a text stays readable."""
    keys = config.groups if config.hierarchical else config.labels
    key = (label_group(label) or label) if config.hierarchical else label
    return COLORS[keys.index(key) % len(COLORS)] if key in keys else COLORS[-1]


def parse_import(raw: bytes, filename: str) -> list[dict[str, Any]]:
    """Read UTF-8 JSONL/CSV, or a TXT file as one text, without evaluating user input."""
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("Файл должен быть не больше 25 МБ. Большие файлы импортируйте через CLI.")
    if Path(filename).suffix.lower().lstrip(".") in (*DOCUMENT_TYPES, "doc"):
        return [{"text": read_document(raw, filename), "external_id": filename}]
    with io.StringIO(raw.decode("utf-8-sig"), newline="") as stream:
        records = parse_records(stream, filename)
    if not records:
        raise ValueError("Файл не содержит элементов.")
    for number, record in enumerate(records, start=1):
        if not isinstance(record.get("text"), str) or not record["text"].strip():
            raise ValueError(f"Элемент {number}: text должен быть непустой строкой.")
    return records


def demo_text_from_file(raw: bytes, filename: str) -> str:
    """Text of an uploaded TXT, Word or PDF file for the demo box, within its length limit."""
    text = read_document(raw, filename)
    if len(text) > MAX_INPUT_CHARS:
        raise ValueError(
            f"{filename}: {len(text)} символов, а в демо помещается {MAX_INPUT_CHARS}. "
            "Сократите текст или загрузите его в проект."
        )
    return text


def add_texts_block(store: Store, config: ProjectConfig, key: str, expanded: bool) -> None:
    """Add texts to the current project without leaving the annotation page."""
    with st.expander("Добавить тексты в этот проект", expanded=expanded):
        with st.form(f"add-texts:{key}", clear_on_submit=True):
            pasted = st.text_area(
                "Вставьте текст",
                max_chars=MAX_INPUT_CHARS,
                height=120,
                placeholder="Один текст целиком: новость, письмо, статья. Абзацы сохраняются.",
            )
            files = st.file_uploader(
                "или загрузите файлы",
                type=[*DOCUMENT_TYPES, "jsonl", "csv"],
                accept_multiple_files=True,
                help="TXT, Markdown, Word (.docx) и PDF — один файл = один текст. "
                'JSONL — по объекту {"text": "..."} в строке, CSV — колонка text. '
                "Текстовые файлы — в UTF-8.",
            )
            submitted = st.form_submit_button("Добавить в очередь", type="primary")
        st.caption(
            "Тексты сразу попадают в очередь проекта; повторы не добавляются. Эксперимент "
            "с контрольной группой и новые проекты — в разделе «Проекты и данные»."
        )
    if not submitted:
        return
    try:
        records = [{"text": pasted.strip()}] if pasted.strip() else []
        for file in files or []:
            records.extend(parse_import(file.getvalue(), file.name))
        if not records:
            raise ValueError("Вставьте текст или выберите файл.")
        count = store.import_items(config.project_id, records)
    except (ValueError, TypeError) as exc:
        st.error(f"Тексты не добавлены: {exc}")
        return
    if count == 0:
        st.info("Такие тексты уже есть в проекте — повторно они не добавляются.")
        return
    skipped = len(records) - count
    st.session_state["notice"] = f"Добавлено текстов: {count}." + (
        f" Уже были в проекте: {skipped}." if skipped else ""
    )
    st.rerun()


def timer_elapsed(timer: dict[str, Any], now: float | None = None) -> float:
    now = time.monotonic() if now is None else now
    return max(0.0, timer["elapsed"] + (now - timer["since"] if timer["running"] else 0.0))


def timer_pause(timer: dict[str, Any], now: float | None = None) -> None:
    if timer["running"]:
        timer["elapsed"] = timer_elapsed(timer, now)
        timer["running"] = False


def timer_resume(timer: dict[str, Any], now: float | None = None) -> None:
    if not timer["running"]:
        timer["since"] = time.monotonic() if now is None else now
        timer["running"] = True


def preview_parts(text: str, entities: list[dict[str, Any]], config: ProjectConfig) -> list[Any]:
    """Split validated spans for annotated_text, which HTML-escapes each part."""
    result: list[Any] = []
    cursor = 0
    for entity in sorted(entities, key=lambda e: (e["start"], e["end"])):
        start, end, label = entity["start"], entity["end"], entity["label"]
        if cursor < start:
            result.append(text[cursor:start])
        result.append(
            (text[start:end], short_caption(label, config), label_color(label, config), "#17212b")
        )
        cursor = end
    if cursor < len(text):
        result.append(text[cursor:])
    return result or [text]


def fragment_occurrences(text: str, fragment: str) -> list[int]:
    """Start positions of non-overlapping occurrences of fragment, left to right."""
    starts: list[int] = []
    position = text.find(fragment) if fragment else -1
    while position != -1:
        starts.append(position)
        position = text.find(fragment, position + len(fragment))
    return starts


def entities_to_rows(text: str, entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Show stored character spans as "fragment, type, occurrence number" rows."""
    rows = []
    for entity in sorted(entities, key=lambda e: (e["start"], e["end"])):
        fragment = text[entity["start"] : entity["end"]]
        starts = fragment_occurrences(text, fragment)
        number = starts.index(entity["start"]) + 1 if entity["start"] in starts else 1
        rows.append({FRAGMENT: fragment, TYPE: entity["label"], OCCURRENCE: number})
    return rows


def _blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    return bool(pd.isna(value))


def editor_payload(edited: pd.DataFrame, text: str) -> dict[str, Any]:
    """Convert editor rows (fragment, type, occurrence) into character-offset entities."""
    entities: list[dict[str, Any]] = []
    for number, row in enumerate(edited.to_dict("records"), start=1):
        fragment, label, occurrence = row.get(FRAGMENT), row.get(TYPE), row.get(OCCURRENCE)
        if _blank(fragment) and _blank(label):
            continue
        if _blank(fragment) or _blank(label):
            raise ValueError(f"Строка {number}: заполните и фрагмент, и тип.")
        fragment = str(fragment).strip()
        if _blank(occurrence):
            occurrence = 1
        if isinstance(occurrence, bool) or float(occurrence) != int(float(occurrence)):
            raise ValueError(f"Строка {number}: номер вхождения должен быть целым числом.")
        occurrence = int(float(occurrence))
        starts = fragment_occurrences(text, fragment)
        if not starts:
            raise ValueError(
                f"Строка {number}: фрагмент «{fragment}» не найден в тексте. "
                "Скопируйте его из текста без изменений, с учётом регистра и окончания."
            )
        if not 1 <= occurrence <= len(starts):
            raise ValueError(
                f"Строка {number}: «{fragment}» встречается в тексте {len(starts)} раз(а), "
                f"а указано вхождение № {occurrence}."
            )
        start = starts[occurrence - 1]
        entities.append({"start": start, "end": start + len(fragment), "label": str(label)})
    entities.sort(key=lambda e: (e["start"], e["end"]))
    for left, right in itertools.pairwise(entities):
        if right["start"] < left["end"]:
            raise ValueError(
                f"Фрагменты «{text[left['start'] : left['end']]}» и "
                f"«{text[right['start'] : right['end']]}» пересекаются. Оставьте один из них."
            )
    return {"entities": entities}


def plural(n: int, one: str, few: str, many: str) -> str:
    """Russian noun form for a count: 1 тип, 2 типа, 5 типов, 21 тип, 102 типа."""
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def label_legend(config: ProjectConfig, used: list[str] | None = None) -> None:
    """Colour key for the types found in this text; every type of the project on request.

    With a detailed schema (about 100 types) only the types of the current text are shown,
    so the annotator is not handed the whole list before the text has been analysed.
    """
    if config.hierarchical:
        order = {label: index for index, label in enumerate(config.labels)}
        found = sorted({label for label in used or [] if label in order}, key=order.__getitem__)
        if found:
            annotated_text(
                *[
                    part
                    for label in found
                    for part in (
                        (short_caption(label, config), label_group(label) or label,
                         label_color(label, config), "#17212b"),
                        " ",
                    )
                ]
            )  # fmt: skip
        st.caption(
            (f"Типов в этом тексте: {len(found)}. " if found else "")
            + f"Всего в проекте {len(config.labels)} "
            + plural(len(config.labels), "тип", "типа", "типов")
            + f" в {len(config.groups)} группах — "
            "в таблице начните вводить название типа, чтобы выбрать любой, или добавьте свой."
        )
        with st.expander(f"Все типы проекта ({len(config.labels)})"):
            for group in config.groups:
                members = [label for label in config.labels if label_group(label) == group]
                st.markdown(
                    f"**{config.group_caption(group)} ({group})**: "
                    + ", ".join(short_caption(label, config) for label in members)
                )
        return
    keys = [(label, short_caption(label, config), label) for label in config.labels]
    annotated_text(
        *[
            part
            for key, caption, code in keys
            for part in ((caption, code, label_color(key, config), "#17212b"), " ")
        ]
    )


def suggested_topics(hint: dict[str, Any] | None) -> list[str]:
    """Main topic of a model hint followed by its ranked alternatives."""
    if not hint or "label" not in hint.get("label", {}):
        return []
    return [hint["label"]["label"], *hint.get("alternatives", [])]


def suggestion_text(config: ProjectConfig, label: dict[str, Any], alternatives: list[str]) -> str:
    text = f"Модель предлагает тему: **{label_caption(label['label'], config)}**"
    if alternatives:
        text += ". Также подходят: " + ", ".join(label_caption(a, config) for a in alternatives)
    return text


def topic_choice(
    config: ProjectConfig,
    ranked: list[str],
    key: str,
    current: str | None = None,
    title: str = "Ваша метка",
    model_ranked: bool = True,
) -> str | None:
    """Pick one label: ranked suggestions first, any other label from a searchable list.

    Without suggestions a short label list is shown as radio buttons and a long one
    (20 topics) as a dropdown, so annotators are not shown all topics as hints.
    """
    ranked = [label for label in dict.fromkeys(ranked) if label in config.labels]
    if not ranked:
        if len(config.labels) <= RADIO_LIMIT:
            return st.radio(
                title,
                config.labels,
                index=config.labels.index(current) if current in config.labels else None,
                format_func=lambda label: label_caption(label, config),
                key=key,
            )
        return st.selectbox(
            title,
            config.labels,
            index=config.labels.index(current) if current in config.labels else None,
            format_func=lambda label: label_caption(label, config),
            placeholder="Начните вводить название темы",
            key=key,
        )
    options = [*ranked, OTHER_TOPIC]
    chosen = st.radio(
        title,
        options,
        index=options.index(current) if current in ranked else None,
        format_func=lambda label: (
            "Другая — выбрать в списке ниже"
            if label == OTHER_TOPIC
            else label_caption(label, config)
            + (
                " (лучшее совпадение)"
                if model_ranked and label == ranked[0] and len(ranked) > 1
                else ""
            )
        ),
        key=key,
    )
    rest = [label for label in config.labels if label not in ranked]
    other = st.selectbox(
        "Другая метка",
        rest,
        index=rest.index(current) if current in rest else None,
        format_func=lambda label: label_caption(label, config),
        placeholder="Если ни одна подсказка не подходит",
        key=f"{key}:other",
    )
    if chosen == OTHER_TOPIC or (chosen is None and other is not None):
        return other
    return chosen


def add_label_form(config: ProjectConfig, key: str, on_add: Any) -> None:
    """Let an annotator add a missing label; on_add(name, group) stores it or raises."""
    if not config.allow_custom_labels:
        return
    noun = "свой тип" if config.task == "ner" else "свою тему"
    if added_message := st.session_state.pop(f"{key}:label-added", None):
        st.success(added_message)
    with st.expander(f"Нет подходящей метки? Добавьте {noun}"):
        with st.form(f"{key}:new-label", clear_on_submit=True):
            name = st.text_input("Название", max_chars=60, placeholder="Например, Футбольный клуб")
            group = (
                st.selectbox(
                    "Группа",
                    config.groups,
                    format_func=lambda g: f"{g} — {config.group_caption(g)}",
                )
                if config.hierarchical
                else None
            )
            added = st.form_submit_button("Добавить метку")
        if added:
            try:
                on_add(name, group)
                st.session_state[f"{key}:label-added"] = (
                    f"Метка «{' '.join(name.split())}» добавлена — выберите её в списке."
                )
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))


def _submit(label: str, **kwargs: Any) -> bool:
    if "shortcut" in inspect.signature(st.form_submit_button).parameters:
        kwargs["shortcut"] = "Ctrl+Enter"
    return st.form_submit_button(label, **kwargs)


@st.cache_resource
def worker_registry() -> tuple[dict[str, subprocess.Popen], threading.Lock]:
    return {}, threading.Lock()


def launch_worker(db_path: str, project_id: str, limit: int, active: bool) -> Path:
    registry, lock = worker_registry()
    key = f"{Path(db_path).resolve()}:{project_id}"
    with lock:
        process = registry.get(key)
        if process is not None and process.poll() is None:
            raise ValueError("Предразметка этого проекта уже запущена в приложении.")
        log_dir = Path(db_path).resolve().parent / "jobs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{project_id}.log"
        command = [
            sys.executable,
            "-m",
            "annotator.cli",
            "--db",
            db_path,
            "prelabel",
            project_id,
            "--limit",
            str(limit),
        ]
        if active:
            command.append("--active")
        with log_path.open("ab") as output:
            registry[key] = subprocess.Popen(
                command,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
        return log_path


def _save_notice(message: str) -> None:
    st.session_state["notice"] = message


def _workspace_key(project_id: str, username: str) -> str:
    # JSON prevents ambiguous names containing separators from sharing state.
    return json.dumps([project_id, username], ensure_ascii=False)


def _pause_all_workspaces() -> None:
    for work in st.session_state.get("workspaces", {}).values():
        timer_pause(work["timer"])


def _logout(store: Store) -> None:
    _pause_all_workspaces()
    username = st.session_state.get("username", "")
    for work in st.session_state.get("workspaces", {}).values():
        if work["username"] == username:
            try:
                store.release_assignment(work["item"]["id"], username)
            except ValueError:
                pass  # A second session may already have completed the assignment.
    st.session_state["workspaces"] = {}
    st.session_state.pop("username", None)
    # Widget state is scoped by user/item; removing old widgets avoids stale drafts.
    for key in list(st.session_state):
        if str(key).startswith(("ann:", "arb:")):
            del st.session_state[key]


def annotator_name(raw: str) -> str:
    """A short login, not a sentence: 2–32 letters, digits, spaces, dots, hyphens; ≤ 3 words."""
    name = " ".join(raw.split())
    if not name:
        raise ValueError("Введите имя или логин, например anna.")
    if name.casefold() in {"model", "arbitrator"}:
        raise ValueError("Имена model и arbitrator заняты системой — выберите другое.")
    if not re.fullmatch(r"[\w.\- ]{2,32}", name) or len(name.split()) > 3:
        raise ValueError(
            "Введите короткое имя или логин, например anna или Анна К. Это поле не для текста: "
            "тексты приходят из очереди проекта, а свой текст можно разметить в «Быстром демо»."
        )
    return name


def _login(store: Store) -> str | None:
    username = st.session_state.get("username")
    if username:
        st.write(f"Аннотатор: **{username}**")
        if st.button("Завершить работу", use_container_width=True):
            _logout(store)
            st.rerun()
        return username
    with st.form("login"):
        name = st.text_input(
            "Ваше имя (логин)",
            max_chars=32,
            placeholder="Например, anna",
            help="Это не поле для текста: тексты приходят из очереди проекта. "
            "Под этим именем сохраняются ваши ответы.",
        )
        submit = st.form_submit_button("Начать работу", type="primary", use_container_width=True)
    if submit:
        try:
            st.session_state["username"] = annotator_name(name)
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.rerun()
    st.caption(
        "Для независимой разметки используйте разные имена. Каждый текст получает два человеческих ответа."
    )
    return None


def _ner_editor(
    config: ProjectConfig, text: str, initial: dict[str, Any], key: str
) -> pd.DataFrame:
    table = pd.DataFrame(
        entities_to_rows(text, initial.get("entities", [])), columns=[FRAGMENT, TYPE, OCCURRENCE]
    ).astype({FRAGMENT: "object", TYPE: "object", OCCURRENCE: "Int64"})
    return st.data_editor(
        table,
        num_rows="dynamic",
        hide_index=True,
        use_container_width=True,
        column_config={
            FRAGMENT: st.column_config.TextColumn(
                FRAGMENT,
                help="Скопируйте имя из текста ровно так, как оно написано.",
                required=True,
            ),
            TYPE: st.column_config.SelectboxColumn(
                TYPE,
                options=config.labels,
                format_func=lambda label: label_caption(str(label), config),
                required=True,
                help=(
                    "Начните вводить название типа, чтобы найти его в списке."
                    if config.hierarchical
                    else ", ".join(label_caption(label, config) for label in config.labels)
                ),
            ),
            OCCURRENCE: st.column_config.NumberColumn(
                OCCURRENCE,
                min_value=1,
                step=1,
                default=1,
                help="Нужен, только если фрагмент встречается несколько раз: 1 — первое упоминание, 2 — второе.",
            ),
        },
        key=key,
    )


def _show_ner_help(config: ProjectConfig, used: list[str] | None = None) -> None:
    label_legend(config, used)
    st.caption(
        "Одна строка таблицы — одна сущность. Чтобы добавить пропущенное имя, впишите его в "
        "пустую строку внизу таблицы и выберите тип. Чтобы убрать ошибку, выделите строку и удалите её. "
        "Позиции в тексте приложение вычислит само."
    )


def annotation_page(store: Store, config: ProjectConfig, username: str) -> None:
    st.subheader("Очередь разметки", anchor=False)
    st.write(config.instruction)
    active = st.toggle(
        "Сначала неоднозначные подсказки",
        key=f"active:{config.project_id}",
        help="Приоритет по расхождению двух промптов, если такая предразметка уже выполнена. Это не вероятность ошибки.",
    )
    key = _workspace_key(config.project_id, username)
    workspaces = st.session_state.setdefault("workspaces", {})
    work = workspaces.get(key)
    item = store.claim_next(config.project_id, username, active=active)
    add_texts_block(store, config, f"{config.project_id}:{username}", expanded=item is None)
    if item is None:
        if work:
            timer_pause(work["timer"])
            workspaces.pop(key, None)
        st.success("Для вашего имени свободных заданий сейчас нет.")
        st.caption(
            "Возможно, вы уже разметили все тексты или оставшиеся задания заняты другими аннотаторами. Двум людям нужно работать под разными именами."
        )
        if st.button("Обновить очередь"):
            st.rerun()
        return
    if work is None or work["item"]["id"] != item["id"]:
        # No model payload is even fetched for the control condition.
        hint = store.get_hint(item["id"]) if item["condition"] == "with_hint" else None
        work = {
            "item": item,
            "username": username,
            "hint": hint,
            "timer": {"elapsed": 0.0, "since": time.monotonic(), "running": True},
            "draft": hint["label"]
            if hint
            else ({"label": None} if config.task == "classification" else {"entities": []}),
            "manual_pause": False,
            "editor_version": 0,
        }
        workspaces[key] = work
    elif not work["manual_pause"]:
        timer_resume(work["timer"])
    widget_key = f"ann:{key}:{item['id']}"
    with st.container(border=True):
        st.caption(
            f"Элемент #{item['id']} · {'классификация' if config.task == 'classification' else 'выделение сущностей'}"
        )
        # st.text prevents Markdown links or instructions in source documents from being rendered as UI.
        st.text(item["text"])
    hint = work["hint"]
    if item["condition"] == "without_hint":
        st.info("Контрольная группа: разметка без подсказки модели.")
    elif hint:
        with st.container(border=True):
            st.markdown("**Предложение модели — проверьте перед сохранением**")
            if config.task == "classification":
                st.markdown(suggestion_text(config, hint["label"], hint.get("alternatives", [])))
            else:
                annotated_text(*preview_parts(item["text"], hint["label"]["entities"], config))
            st.caption(
                f"{hint.get('model_id', config.model_id)} · промпт {hint.get('prompt_version', config.prompt_version)}"
            )
    else:
        st.info(
            "Подсказки для этого текста пока нет. Можно разметить вручную или сначала запустить предразметку. Для эксперимента подготовьте подсказки до начала работы."
        )
        if st.button("Проверить готовность подсказки", key=f"hint:{key}:{item['id']}"):
            available = store.get_hint(item["id"])
            if available:
                work["hint"] = available
            st.rerun()

    time_col, pause_col = st.columns([3, 1])
    time_col.caption(
        f"Учтённое время: {timer_elapsed(work['timer']):.1f} с. При переходе в другой раздел таймер приостанавливается."
    )
    if pause_col.button(
        "Продолжить" if work["manual_pause"] else "Пауза",
        key=f"pause:{widget_key}",
        use_container_width=True,
    ):
        work["manual_pause"] = not work["manual_pause"]
        timer_pause(work["timer"]) if work["manual_pause"] else timer_resume(work["timer"])
        st.rerun()
    st.caption(
        "Если отходите от компьютера, нажмите «Пауза». Фоновая вкладка сама не определяет ваше внимание."
    )
    if config.task == "ner":
        _show_ner_help(config, [e["label"] for e in work["draft"].get("entities", [])])
    add_label_form(
        config,
        widget_key,
        lambda name, group: store.add_label(config.project_id, name, username, group),
    )
    with st.form(f"form:{widget_key}"):
        if config.task == "classification":
            chosen = topic_choice(
                config,
                suggested_topics(hint) if item["condition"] == "with_hint" else [],
                f"{widget_key}:label",
                current=work["draft"].get("label"),
            )
            draft = {"label": chosen}
        else:
            edited = _ner_editor(
                config,
                item["text"],
                work["draft"],
                f"{widget_key}:entities:{work['editor_version']}",
            )
        st.caption(
            "Проверьте ответ и сохраните. Tab — переход между полями; стрелки — выбор класса; Enter на кнопке — сохранить."
        )
        submitted = _submit(
            "Сохранить и перейти дальше",
            type="primary",
            use_container_width=True,
            disabled=work["manual_pause"],
        )
        preview_requested = False
        if config.task == "ner":
            preview_requested = st.form_submit_button("Обновить предпросмотр")
    if config.task == "classification":
        work["draft"] = draft
    if preview_requested:
        try:
            work["draft"] = validate_label(
                config, item["text"], editor_payload(edited, item["text"])
            )
            work["editor_version"] += 1
            st.rerun()
        except (ValueError, TypeError, KeyError) as exc:
            st.error(f"Проверьте сущности: {exc}")
    if submitted:
        try:
            payload = (
                draft if config.task == "classification" else editor_payload(edited, item["text"])
            )
            payload = validate_label(config, item["text"], payload)
            work["draft"] = payload
            store.save_annotation(
                item["id"],
                username,
                payload,
                timer_elapsed(work["timer"]),
                hint_shown=hint is not None and item["condition"] == "with_hint",
            )
            workspaces.pop(key, None)
            _save_notice("Разметка сохранена. Спасибо!")
            st.rerun()
        except (ValueError, TypeError, KeyError) as exc:
            st.error(f"Не удалось сохранить: {exc}")
    if config.task == "ner":
        try:
            preview = validate_label(config, item["text"], editor_payload(edited, item["text"]))
            st.caption(
                "Чтобы увидеть изменения до сохранения, нажмите «Обновить предпросмотр». Если сущностей нет, удалите все строки."
            )
            annotated_text(*preview_parts(item["text"], preview["entities"], config))
        except (ValueError, TypeError, KeyError):
            st.caption("Предпросмотр появится после ввода корректных границ и типов сущностей.")


TASKS = {"classification": TASK_CLASSIFICATION, "ner": TASK_NER}


def _open_project(project_id: str, task: str) -> None:
    st.session_state["task_selector"] = task
    st.session_state["project_selector"] = project_id


def project_selector(store: Store, projects: list[dict[str, Any]], page: str) -> str | None:
    """The task switch (same wording as the demo), then the projects of that task."""
    tasks = [task for task in TASKS if any(row["task"] == task for row in projects)]
    tasks += [task for task in TASKS if task not in tasks]
    if st.session_state.get("task_selector") not in TASKS:
        st.session_state["task_selector"] = tasks[0]
    task: str = st.radio(
        "Задача",
        list(TASKS),
        format_func=lambda key: TASKS[key],
        horizontal=True,
        key="task_selector",
    )
    # Working projects first, then the read-only demonstrations.
    ordered = sorted(
        (row for row in projects if row["task"] == task),
        key=lambda row: (row["demo"], row["name"]),
    )
    if not ordered:
        st.info("Проектов с этой задачей пока нет. Создайте его в разделе «Проекты и данные».")
        return None
    disputes = dispute_counts(store) if page == "Разногласия" else {}
    names = {
        row["project_id"]: row["name"]
        + (" · демо" if row["demo"] else "")
        + (f" · спорных: {disputes[row['project_id']]}" if disputes.get(row["project_id"]) else "")
        for row in ordered
    }
    if st.session_state.get("project_selector") not in names:
        st.session_state["project_selector"] = next(iter(names))
    return str(
        st.selectbox(
            "Проект",
            list(names),
            format_func=lambda pid: names[pid],
            key="project_selector",
            help="Проект — это задача, список меток и очередь текстов. Демо-проекты заполнены "
            "учебными ответами для показа статистики и арбитража.",
        )
    )


def dispute_counts(store: Store) -> dict[str, int]:
    """Open disagreements per project, for the project selector and the empty page."""
    return {
        row["project_id"]: len(store.disagreements(row["project_id"]))
        for row in store.list_projects()
    }


def disagreements_page(store: Store, config: ProjectConfig, username: str | None) -> None:
    disputes = store.disagreements(config.project_id)
    if not disputes:
        st.success(
            "В этом проекте спорных текстов нет: либо два человека ответили одинаково, "
            "либо у текстов ещё нет двух ответов."
        )
        others = {
            row["project_id"]: row
            for row in store.list_projects()
            if row["project_id"] != config.project_id
        }
        counts = {pid: n for pid, n in dispute_counts(store).items() if pid in others and n}
        if counts:
            st.write("Спорные тексты есть в других проектах:")
            for pid, n in counts.items():
                st.button(
                    f"Открыть «{others[pid]['name']}» — спорных: {n}",
                    key=f"open_disputes:{pid}",
                    on_click=_open_project,
                    args=(pid, others[pid]["task"]),
                )
        return
    st.write(f"Спорных текстов: **{len(disputes)}**")
    selected = st.selectbox(
        "Элемент",
        [row["id"] for row in disputes],
        format_func=lambda value: f"Текст #{value}",
        key=f"dispute:{config.project_id}",
    )
    item = next(row for row in disputes if row["id"] == selected)
    st.text(item["text"])
    for response in item["annotations"]:
        with st.container(border=True):
            st.write(f"**{response['annotator']}**")
            if config.task == "classification":
                st.write(label_caption(response["label"]["label"], config))
            else:
                annotated_text(*preview_parts(item["text"], response["label"]["entities"], config))
    hint = store.get_hint(selected)
    if hint:
        with st.container(border=True):
            st.caption(f"Подсказка модели {hint['model_id']} — для справки, не голос")
            if config.task == "classification":
                st.write(
                    ", ".join(
                        label_caption(label, config)
                        for label in [hint["label"]["label"], *hint["alternatives"]]
                    )
                )
            else:
                annotated_text(*preview_parts(item["text"], hint["label"]["entities"], config))
    key = f"arb:{config.project_id}:{selected}"
    if config.task == "ner":
        _show_ner_help(
            config,
            [e["label"] for r in item["annotations"] for e in r["label"]["entities"]],
        )
    add_label_form(
        config,
        key,
        lambda name, group: store.add_label(config.project_id, name, username or "arbiter", group),
    )
    with st.form(f"{key}:form"):
        arbitrator = st.text_input(
            "Имя арбитра",
            value=username or "",
            max_chars=32,
            placeholder="Например, arbiter",
            key=f"{key}:name",
        )
        if config.task == "classification":
            # The two answers come first; any other topic stays one click away.
            label = topic_choice(
                config,
                [response["label"]["label"] for response in item["annotations"]],
                f"{key}:label",
                title="Итоговая метка",
                model_ranked=False,
            )
        else:
            # Start from the first answer: the arbitrator usually edits a few rows.
            first = item["annotations"][0]["label"] if item["annotations"] else {"entities": []}
            edited = _ner_editor(config, item["text"], first, f"{key}:entities")
        confirmed = st.checkbox(
            "Я проверил(а) текст и оба варианта разметки", key=f"{key}:confirmed"
        )
        save = _submit("Сохранить решение арбитра", type="primary")
    if save:
        try:
            if not confirmed:
                raise ValueError("Подтвердите, что проверили текст и оба варианта.")
            payload = (
                {"label": label}
                if config.task == "classification"
                else editor_payload(edited, item["text"])
            )
            payload = validate_label(config, item["text"], payload)
            store.adjudicate(selected, annotator_name(arbitrator), payload)
            _save_notice("Решение арбитра сохранено.")
            st.rerun()
        except (ValueError, TypeError, KeyError) as exc:
            st.error(str(exc))


def news20_comparison(store: Store, config: ProjectConfig) -> None:
    project_id = config.project_id
    with st.expander("Сравнить ответы по одной новости"):
        with closing(store.connect()) as conn:
            items = {
                row["id"]: row
                for row in conn.execute(
                    "SELECT id, external_id, text FROM item WHERE project_id=? ORDER BY id",
                    (project_id,),
                )
            }
        if items:
            item_id = st.selectbox(
                "Новость",
                list(items),
                format_func=lambda key: items[key]["external_id"] or str(key),
                key="news20_item",
            )
            st.text(items[item_id]["text"])
            rows = [
                row for row in export_rows(store, project_id, "all") if row["item_id"] == item_id
            ]
            reviewers = {
                r["annotator"]: label_caption(r["label"]["label"], config)
                for r in rows
                if r["source"] == "human"
            }
            model = next(
                (
                    ", ".join(
                        label_caption(label, config)
                        for label in [r["label"]["label"], *r.get("alternatives", [])]
                    )
                    for r in rows
                    if r["source"] == "model"
                ),
                "—",
            )
            decision = next((r for r in rows if r["source"] == "adjudication"), None)
            final = "—"
            if decision:
                status = f"Решение арбитра · {decision['annotator']}"
                final = label_caption(decision["label"]["label"], config)
            elif len(reviewers) < 2:
                status = "Ожидает ответов разметчиков"
            elif len(set(reviewers.values())) == 1:
                status = "Согласие разметчиков"
                final = next(iter(reviewers.values()))
            else:
                status = "Ожидает решения арбитра"
            labels = {"Qwen": model, "demo-A": "—", "demo-B": "—", **reviewers, "Итог": final}
            st.dataframe(
                [{"Источник": source, "Метка": label} for source, label in labels.items()],
                hide_index=True,
                use_container_width=True,
            )
            st.caption(status)
        else:
            st.caption("В проекте пока нет текстов.")
    if NEWS20_COMPARISON.is_file():
        st.download_button(
            "Скачать исходную таблицу 20 новостей (CSV)",
            NEWS20_COMPARISON.read_bytes(),
            file_name="news20-comparison.csv",
            mime="text/csv;charset=utf-8",
            help="Снимок исходных текстов, подсказок Qwen и двух учебных ответов. Текущие решения арбитра доступны в разделе «Экспорт».",
        )


def stats_page(store: Store, config: ProjectConfig) -> None:
    st.subheader("Прогресс и качество")
    if (
        config.demo
        and config.project_id in {"demo-news20", "demo-news20-topics"}
        and config.task == "classification"
    ):
        news20_comparison(store, config)
    counts = store.stats(config.project_id)
    columns = st.columns(4)
    columns[0].metric("Текстов", counts.get("items", 0))
    columns[1].metric("Человеческих ответов", counts.get("human_annotations", 0))
    columns[2].metric("С двумя ответами", counts.get("completed_items", 0))
    columns[3].metric("Подсказок модели", counts.get("model_annotations", 0))
    total = counts.get("items", 0)
    st.progress(
        min(1.0, counts.get("human_annotations", 0) / (2 * total)) if total else 0.0,
        text="Готовность двойной разметки",
    )
    report = build_report(store, config.project_id)
    st.markdown("#### Согласие, принятие подсказок и время")
    st.caption(
        "Cohen’s κ считается только на совпадающих элементах. null означает, что метрика пока не определена. Для NER дополнительно используются BIO-токены и совпадение границ сущностей."
    )

    def metric_value(value: float | None, percent: bool = False) -> str:
        if value is None:
            return "—"
        return f"{value:.1%}" if percent else f"{value:.3f}"

    human = report["human_human"]["pooled"]
    model = report["human_model"]["pooled"]
    human_kappa = human.get("token_bio", human)
    model_kappa = model.get("token_bio", model)
    metrics = st.columns(3)
    metrics[0].metric(
        "κ: человек / человек",
        metric_value(human_kappa.get("kappa")),
        help=human_kappa.get("reason") or "Согласие с поправкой на случайное совпадение.",
    )
    metrics[1].metric(
        "κ: человек / модель",
        metric_value(model_kappa.get("kappa")),
        help=model_kappa.get("reason") or "Сравнение на элементах с обеими разметками.",
    )
    metrics[2].metric(
        "Подсказки приняты без правок",
        metric_value(report["hint_acceptance"]["rate"], percent=True),
        help="Доля точных совпадений среди ответов, для которых подсказка была показана.",
    )
    if config.task == "ner":
        first, second = st.columns(2)
        first.metric("Span F1: человек / человек", metric_value(human.get("span_f1")))
        second.metric("Span F1: человек / модель", metric_value(model.get("span_f1")))
    if "group_level" in report:
        groups = report["group_level"]
        first, second = st.columns(2)
        first.metric(
            "Span F1 по группам: человек / человек",
            metric_value(groups["human_human"].get("span_f1")),
            help="Типы сведены к группам PER, ORG, LOC, MISC: совпадение «что это имя и какого рода».",
        )
        second.metric(
            "Span F1 по группам: человек / модель",
            metric_value(groups["human_model"].get("span_f1")),
        )
    if config.task == "classification" and report["suggestion_hits"]["annotations"]:
        st.metric(
            "Тема человека среди подсказок модели",
            metric_value(report["suggestion_hits"]["rate"], percent=True),
            help="Доля ответов, в которых выбранная человеком тема совпала с главной или дополнительной темой модели.",
        )
    if report["label_usage"]:
        st.markdown("#### Какие метки используются")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Метка": label_caption(row["label"], config),
                        "Люди": row["human"],
                        "Модель": row["model"],
                        "Арбитр": row["adjudication"],
                        "Добавлена разметчиком": "да" if row["custom"] else "",
                    }
                    for row in report["label_usage"][:20]
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            f"Показаны до 20 самых частых меток из {len(config.labels)}. Полный список — в подробном отчёте."
        )
    rows = []
    for condition, title in [("with_hint", "С подсказками"), ("without_hint", "Без подсказок")]:
        speed = report["speed"]["by_condition"][condition]
        group = report["experiment"]["groups"][condition]
        rows.append(
            {
                "Группа": title,
                "Текстов": group["items"],
                "С двумя ответами": group["completed_items"],
                "Ответов": speed["annotations"],
                "С замером времени": speed["timed_annotations"],
                "Среднее, с": speed["mean_seconds"],
                "Медиана, с": speed["median_seconds"],
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    if not report["experiment"]["complete"]:
        st.info(
            "Эксперимент ещё не завершён: требуется по 100 текстов с двумя ответами в каждой группе."
        )
    with st.expander("Подробный отчёт: пары аннотаторов, эталон, ограничения"):
        st.json(report, expanded=True)
    st.download_button(
        "Скачать отчёт JSON",
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        file_name=f"{config.project_id}-report.json",
        mime="application/json",
    )
    st.caption(
        "Эксперимент требует реальной независимой разметки: 100 текстов с подсказками и 100 без. Показатели времени описывают собранные наблюдения, а не доказывают причинный эффект модели."
    )


def export_page(store: Store, config: ProjectConfig) -> None:
    st.subheader("Готовый датасет")
    st.write(
        "По умолчанию в экспорт попадают только тексты с совпавшими ответами двух людей или решением арбитра."
    )
    formats = ["jsonl", "csv", "parquet"] + (["conll"] if config.task == "ner" else [])
    fmt = st.selectbox("Формат", formats, key=f"format:{config.project_id}")
    policy = st.radio(
        "Какие данные выгрузить",
        ["consensus", "all"],
        format_func=lambda value: (
            "Итоговая согласованная разметка"
            if value == "consensus"
            else "Все сохранённые ответы (для аудита)"
        ),
        key=f"policy:{config.project_id}",
    )
    if fmt == "conll":
        st.caption(
            "CoNLL: токен и BIO-метка, пустая строка между текстами. Для исходных символьных границ используйте JSONL."
        )
    groups = config.hierarchical and st.checkbox(
        "Только группы PER / ORG / LOC / MISC",
        key=f"groups:{config.project_id}",
        help="Подробные типы (ORG · Компания) заменяются группой (ORG) — удобно для обучения обычной NER-модели.",
    )
    export_key = f"export:{config.project_id}:{fmt}:{policy}:{groups}"
    if st.button("Подготовить экспорт", type="primary"):
        try:
            with tempfile.TemporaryDirectory(prefix="annotation-export-") as tmp:
                path = Path(tmp) / f"{config.project_id}.{fmt}"
                count = export_data(
                    store, config.project_id, path, format=fmt, policy=policy, groups=groups
                )
                st.session_state[export_key] = {"data": path.read_bytes(), "count": count}
        except (ValueError, TypeError, OSError) as exc:
            st.error(f"Экспорт не выполнен: {exc}")
    saved = st.session_state.get(export_key)
    if saved is not None:
        st.success(f"Записей в подготовленном файле: {saved['count']}")
        st.download_button(
            "Скачать файл",
            saved["data"],
            file_name=f"{config.project_id}-{policy}.{fmt}",
            mime={
                "jsonl": "application/x-ndjson",
                "csv": "text/csv",
                "parquet": "application/octet-stream",
                "conll": "text/plain",
            }[fmt],
        )
        st.caption(
            "Это снимок на момент подготовки. После новой разметки подготовьте экспорт заново."
        )


def prelabel_page(store: Store, config: ProjectConfig, db_path: str) -> None:
    total = store.stats(config.project_id)["items"]
    pending = len(store.pending_model_items(config.project_id))
    columns = st.columns(3)
    columns[0].metric("Текстов в проекте", total)
    columns[1].metric("С подсказкой", total - pending)
    columns[2].metric("Ожидают подсказки", pending)
    if total and not pending:
        st.success(
            "У всех текстов уже есть подсказки, запускать предразметку не нужно. "
            "Она понадобится, когда в проект добавят новые тексты."
        )
    if config.demo:
        st.info(
            "Чтобы запросить новые подсказки, выберите рабочий проект новостей или именованных сущностей."
        )
        return
    try:
        settings = load_llm_settings()
    except ValueError as exc:
        st.warning(str(exc))
        return
    st.write(f"Модель: **{settings.model}** · версия промпта: **{config.prompt_version}**")
    st.caption(
        "Приложение отправляет текст в настроенный HTTP API модели. Проверенные подсказки сохраняются в SQLite."
    )
    with st.form(f"prelabel:{config.project_id}"):
        limit = st.number_input(
            "Максимум текстов за запуск", min_value=1, max_value=100000, value=200, step=10
        )
        active = st.checkbox(
            "Два промпта для активного отбора",
            help="Расхождение ответов даёт приоритет в очереди. Потребуется примерно вдвое больше генераций.",
        )
        launch = st.form_submit_button("Запустить предразметку", type="primary")
    if launch:
        try:
            launch_worker(db_path, config.project_id, int(limit), active)
            st.success("Фоновый процесс запущен. Можно продолжать работу в другом разделе.")
        except (ValueError, OSError) as exc:
            st.error(str(exc))
    if st.button("Обновить состояние", key="refresh_prelabel"):
        st.rerun()
    status_path = Path(db_path).resolve().parent / f".prelabel-{config.project_id}.status.json"
    if status_path.exists():
        try:
            st.json(json.loads(status_path.read_text()), expanded=False)
        except (OSError, json.JSONDecodeError):
            st.caption("Состояние обновляется; нажмите «Обновить состояние».")
    processes, _ = worker_registry()
    process = processes.get(f"{Path(db_path).resolve()}:{config.project_id}")
    if process is not None:
        code = process.poll()
        st.caption(
            "Процесс работает." if code is None else f"Процесс завершён, код выхода: {code}."
        )
    log_path = Path(db_path).resolve().parent / "jobs" / f"{config.project_id}.log"
    if log_path.exists():
        with st.expander("Журнал последнего запуска"), log_path.open("rb") as logfile:
            logfile.seek(max(0, log_path.stat().st_size - 12000))
            st.code(logfile.read().decode("utf-8", errors="replace"), language="text")


def projects_page(store: Store, selected: ProjectConfig | None) -> None:
    st.subheader("Проекты и исходные данные")
    st.markdown("#### 1. Описание проекта")
    st.caption(
        "YAML задаёт тип задачи, список меток и инструкции. Для другой схемы меток или промпта создайте отдельный проект: это сохраняет сравнимость результатов."
    )
    template = load_project(
        Path(__file__).resolve().parents[1] / "project" / "news.yaml"
    ).definition()
    template.update(project_id="my-news", name="Мои новости")
    st.download_button(
        "Пример YAML",
        yaml.safe_dump(template, allow_unicode=True, sort_keys=False),
        file_name="project.yaml",
        mime="application/yaml",
    )
    with st.form("project_upload"):
        uploaded = st.file_uploader("Загрузить описание YAML", type=["yaml", "yml"])
        create = st.form_submit_button("Создать проект", type="primary")
    if create:
        try:
            if uploaded is None:
                raise ValueError("Сначала выберите YAML-файл.")
            if uploaded.size > 1024 * 1024:
                raise ValueError("YAML-файл должен быть меньше 1 МБ.")
            config = ProjectConfig.model_validate(
                yaml.safe_load(uploaded.getvalue().decode("utf-8-sig"))
            )
            store.init_project(config)
            _save_notice(f"Проект «{config.name}» создан. Выберите его в поле «Проект».")
            st.rerun()
        except (ValueError, TypeError, yaml.YAMLError) as exc:
            st.error(f"Описание не принято: {exc}")
    st.markdown("#### 2. Импорт текстов")
    if selected is None:
        st.info("Создайте проект, затем выберите его для импорта.")
        return
    st.write(f"Данные будут добавлены в **{selected.name}**.")
    st.caption(
        'JSONL: по одному объекту {"text": "..."} в строке. CSV: колонка text. Необязательный gold — эталонная разметка в JSON, скрытая от аннотаторов.'
    )
    with st.form(f"data_upload:{selected.project_id}"):
        data = st.file_uploader(
            "Файл данных",
            type=["jsonl", "csv", *DOCUMENT_TYPES],
            key=f"data:{selected.project_id}",
            help="JSONL или CSV — много текстов в одном файле; TXT, Word (.docx), PDF — один текст.",
        )
        experiment = st.checkbox(
            "Распределить тексты поровну: с подсказками / без подсказок",
            help="Для полного эксперимента импортируйте 200 уникальных текстов одним файлом. Группа фиксируется при импорте и одинакова для обоих аннотаторов.",
        )
        load = st.form_submit_button("Импортировать", type="primary")
    if load:
        try:
            if data is None:
                raise ValueError("Сначала выберите файл с текстами.")
            rows = parse_import(data.getvalue(), data.name)
            count = store.import_items(selected.project_id, rows, experiment=experiment)
            st.success(f"Добавлено новых текстов: {count}. Дубликаты не добавляются повторно.")
            if experiment and count != 200:
                st.warning(
                    "Для запланированного эксперимента нужно 200 уникальных текстов: по 100 в каждой группе. Проверьте состав групп в отчёте."
                )
        except (ValueError, TypeError) as exc:
            st.error(f"Импорт не выполнен: {exc}")
    with st.expander("Текущая схема проекта"):
        st.code(
            yaml.safe_dump(selected.definition(), allow_unicode=True, sort_keys=False),
            language="yaml",
        )


def demo_examples(name: str) -> tuple[dict[str, str], dict[str, str]]:
    """Return {title: text} and {title: language marker} for the demo picker."""
    texts: dict[str, str] = {}
    languages: dict[str, str] = {}
    for title, text in SHORT_EXAMPLES[name].items():
        texts[title] = text
        languages[title] = "RU" if any("а" <= ch.lower() <= "я" for ch in text) else "EN"
    for row in read_records(ROOT / "data/examples" / f"documents-{name}.jsonl"):
        texts[row["title"]] = row["text"]
        languages[row["title"]] = str(row.get("external_id", "")).split("-")[0].upper() or "—"
    texts[OWN_TEXT] = ""
    return texts, languages


def _show_suggestion(
    config: ProjectConfig, text: str, suggestion: dict[str, Any], alternatives: list[str]
) -> None:
    if config.task == "classification":
        st.markdown(suggestion_text(config, suggestion, alternatives))
    elif suggestion["entities"]:
        st.markdown(f"Модель нашла фрагментов: **{len(suggestion['entities'])}**")
        annotated_text(*preview_parts(text, suggestion["entities"], config))
    else:
        st.markdown("Модель не нашла в тексте имён, организаций или мест.")


def _difference(
    config: ProjectConfig, suggestion: dict[str, Any] | None, final: dict[str, Any]
) -> str:
    if suggestion is None:
        return "Разметка выполнена вручную: подсказки модели не было."
    if suggestion == final:
        return "Вы приняли подсказку модели без изменений."
    if config.task == "classification":
        return (
            f"Вы исправили тему: {label_caption(suggestion['label'], config)} → "
            f"{label_caption(final['label'], config)}."
        )
    before = {(e["start"], e["end"], e["label"]) for e in suggestion["entities"]}
    after = {(e["start"], e["end"], e["label"]) for e in final["entities"]}
    return (
        f"Вы исправили подсказку: добавлено {len(after - before)}, "
        f"удалено или изменено {len(before - after)} фрагментов."
    )


def demo_config(name: str) -> ProjectConfig:
    """Bundled project plus labels added in this browser session (the demo has no database)."""
    config = load_project(ROOT / "project" / f"{name}.yaml")
    added = st.session_state.setdefault("demo_labels", {}).setdefault(name, {})
    if not added:
        return config
    return config.model_copy(
        update={"labels": [*config.labels, *added], "label_names": {**config.label_names, **added}}
    )


def _add_demo_label(name: str, config: ProjectConfig, caption: str, group: str | None) -> str:
    label, caption = config.new_label(caption, group)
    st.session_state["demo_labels"][name][label] = caption
    return label


def demo_stats() -> dict[str, Any]:
    """Counters of this browser session; they reset when the page is reloaded."""
    if "demo_stats" not in st.session_state:
        st.session_state["demo_stats"] = {
            key: list(value) if isinstance(value, list) else value
            for key, value in DEMO_STATS.items()
        }
    return st.session_state["demo_stats"]


def show_demo_metrics() -> None:
    stats = demo_stats()
    with st.expander(f"Метрики этой сессии · подсказок: {stats['hints']}"):
        columns = st.columns(4)
        columns[0].metric("Подсказок получено", stats["hints"])
        columns[1].metric("Принято без изменений", stats["accepted"])
        columns[2].metric("Исправлено", stats["corrected"])
        seconds = stats["seconds"]
        columns[3].metric(
            "Среднее время ответа",
            f"{sum(seconds) / len(seconds):.1f} с" if seconds else "—",
        )
        confirmed = stats["accepted"] + stats["corrected"]
        notes = []
        if confirmed:
            notes.append(f"Доля принятых подсказок: {stats['accepted'] / confirmed:.0%}.")
        if stats["manual"]:
            notes.append(f"Размечено вручную без подсказки: {stats['manual']}.")
        if stats["failed"]:
            notes.append(f"Модель не ответила: {stats['failed']} раз(а).")
        st.caption(
            " ".join(notes)
            or "Счётчики растут, когда вы получаете подсказку и подтверждаете разметку."
        )
        st.caption(
            "События записываются в журнал приложения (`event`: `demo_hint`, `demo_confirmed`)."
        )


def _hint_size(config: ProjectConfig, suggestion: dict[str, Any], alternatives: list[str]) -> int:
    if config.task == "classification":
        return 1 + len(alternatives)
    return len(suggestion["entities"])


def demo_page() -> None:
    st.header("Модель предлагает — человек решает", anchor=False)
    # Drawn after the steps below, so the counters already include this run's actions.
    metrics_slot = st.container()
    try:
        _demo_steps()
    finally:
        with metrics_slot:
            show_demo_metrics()


def _demo_steps() -> None:

    st.subheader("Шаг 1. Выберите задачу и текст", anchor=False)
    task = st.radio("Задача", [TASK_CLASSIFICATION, TASK_NER], horizontal=True)
    news = task == TASK_CLASSIFICATION
    name = "news" if news else "ner"
    config = demo_config(name)
    if news:
        st.caption(
            f"Тем в проекте: {len(config.labels)}. Модель прочитает текст и предложит "
            f"до {config.suggestions} подходящих — остальные темы доступны в списке."
        )
    else:
        st.caption(
            "Модель находит имена людей, организаций, мест и другие имена собственные, "
            f"а затем выбирает для каждого подробный тип — их {len(config.labels)} в "
            f"{len(config.groups)} группах. Типы этого текста появятся после подсказки."
        )
    examples, languages = demo_examples(name)
    selected = st.selectbox(
        "Пример текста",
        list(examples),
        key=f"demo-example:{name}",
        format_func=lambda title: title if title == OWN_TEXT else f"{languages[title]} · {title}",
        help="Есть короткие и длинные примеры на русском (RU) и английском (EN). Любой текст можно отредактировать.",
    )
    text_key = f"demo-text:{name}:{selected}"
    # The box keeps its own state so that a loaded file can replace the example text.
    st.session_state.setdefault(text_key, examples[selected])
    upload_key = f"demo-file:{name}:{selected}"

    def load_file() -> None:
        file = st.session_state.get(upload_key)
        if file is None:
            return
        try:
            st.session_state[text_key] = demo_text_from_file(file.getvalue(), file.name)
            st.session_state.pop("demo-file-error", None)
        except ValueError as exc:
            st.session_state["demo-file-error"] = str(exc)

    st.file_uploader(
        "Или загрузите файл: TXT, Word (.docx), PDF",
        type=list(DOCUMENT_TYPES),
        key=upload_key,
        on_change=load_file,
        help="Текст файла появится в поле ниже; его можно отредактировать. Скан без текстового "
        "слоя прочитать нельзя.",
    )
    with st.expander("Примеры файлов для загрузки"):
        st.caption(
            "Скачайте пример и загрузите его кнопкой выше. Тексты и имена в них придуманы для демо."
        )
        for path, about in SAMPLE_FILES:
            if path.exists():
                st.download_button(
                    f"{path.name} — {about}",
                    path.read_bytes(),
                    file_name=path.name,
                    key=f"sample:{name}:{selected}:{path.name}",
                )
    if error := st.session_state.pop("demo-file-error", None):
        st.error(error)
    text = st.text_area(
        "Текст для разметки",
        key=text_key,
        max_chars=MAX_INPUT_CHARS,
        height=96 if len(st.session_state[text_key]) < 200 else 280,
        placeholder="Вставьте свой текст на русском или английском. Абзацы сохраняются.",
    )
    identity = (task, selected, text)
    state = st.session_state.get("demo_result")
    if state is not None and state["input"] != identity:
        st.session_state.pop("demo_result")
        state = None

    st.subheader("Шаг 2. Получите подсказку модели", anchor=False)
    if st.button("Получить подсказку", type="primary"):
        if not text.strip():
            st.warning("Введите текст для разметки.")
            return
        suggestion = None
        alternatives: list[str] = []
        model = None
        seconds = None
        try:
            client = OpenAIChatClient()
            started = time.monotonic()
            with st.spinner("Модель читает текст… На CPU это занимает несколько секунд."):
                predicted = predict_suggestion(config, text, client)
                suggestion, alternatives = predicted["label"], predicted["alternatives"]
            seconds = time.monotonic() - started
            model = client.model
            stats = demo_stats()
            stats["hints"] += 1
            stats["seconds"].append(seconds)
            LOG.info(
                "Demo hint received",
                extra={
                    "event": "demo_hint",
                    "task": config.task,
                    "model": model,
                    "seconds": round(seconds, 3),
                    "text_chars": len(text),
                    "labels": _hint_size(config, suggestion, alternatives),
                },
            )
        except (ValueError, TypeError, OSError, httpx.HTTPError) as exc:
            demo_stats()["failed"] += 1
            LOG.warning(
                "Demo hint failed",
                extra={
                    "event": "demo_hint_failed",
                    "task": config.task,
                    "text_chars": len(text),
                    "error": type(exc).__name__,
                },
            )
            st.error(
                f"Модель не дала подсказку: {exc}. Проверьте статус модели на боковой панели "
                "или разметьте текст вручную в шаге 3."
            )
        if suggestion is not None or state is None:
            revision = st.session_state.get("demo_revision", 0) + 1
            st.session_state["demo_revision"] = revision
            state = {
                "input": identity,
                "suggestion": suggestion,
                "alternatives": alternatives,
                "model": model,
                "seconds": seconds,
                "revision": revision,
            }
            st.session_state["demo_result"] = state
    if state is None:
        st.caption("Нажмите кнопку: текст уйдёт на сервер модели через OpenAI-совместимый API.")
        return

    suggestion = state["suggestion"]
    with st.container(border=True):
        if suggestion is None:
            st.markdown("Подсказки нет. Заполните разметку вручную или повторите запрос.")
        else:
            _show_suggestion(config, text, suggestion, state.get("alternatives", []))
            st.caption(f"{state['model']} · ответ за {state.get('seconds') or 0:.1f} с")

    st.subheader("Шаг 3. Проверьте и исправьте", anchor=False)
    if "confirmed" not in state:
        add_label_form(
            config,
            f"demo-label:{name}",
            lambda caption, group: _add_demo_label(name, config, caption, group),
        )
        if news:
            choice = topic_choice(
                config,
                suggested_topics(
                    {"label": suggestion, "alternatives": state.get("alternatives", [])}
                    if suggestion is not None
                    else None
                ),
                f"demo-choice:{state['revision']}",
                current=suggestion["label"] if suggestion is not None else None,
            )
        else:
            _show_ner_help(config, [e["label"] for e in (suggestion or {}).get("entities", [])])
            edited = _ner_editor(
                config, text, suggestion or {}, f"demo-entities:{state['revision']}"
            )
            try:
                preview = validate_label(config, text, editor_payload(edited, text))
                st.caption("Так разметка будет выглядеть после подтверждения:")
                annotated_text(*preview_parts(text, preview["entities"], config))
            except (ValueError, TypeError, KeyError) as exc:
                st.warning(str(exc))
        if st.button("Подтвердить разметку", type="primary"):
            if news and choice is None:
                st.warning("Выберите тему текста.")
                return
            try:
                payload = {"label": choice} if news else editor_payload(edited, text)
                state["confirmed"] = validate_label(config, text, payload)
            except (ValueError, TypeError, KeyError) as exc:
                st.error(f"Проверьте разметку: {exc}")
                return
            if suggestion is None:
                outcome = "manual"
            else:
                outcome = "accepted" if suggestion == state["confirmed"] else "corrected"
            demo_stats()[outcome] += 1
            LOG.info(
                "Demo annotation confirmed",
                extra={
                    "event": "demo_confirmed",
                    "task": config.task,
                    "outcome": outcome,
                    "text_chars": len(text),
                },
            )
            st.rerun()
        return

    final = state["confirmed"]
    st.success(f"Разметка подтверждена. {_difference(config, suggestion, final)}")
    st.subheader("Шаг 4. Сохраните результат", anchor=False)
    record = {
        "text": text,
        "task": config.task,
        "model": state["model"],
        "suggestion": suggestion,
        "alternatives": state.get("alternatives", []),
        "label": final,
        "label_names": {
            label: short_caption(label, config)
            for label in ([final["label"]] if news else [e["label"] for e in final["entities"]])
        },
        "accepted_without_changes": suggestion == final,
    }
    if not news and final["entities"]:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        FRAGMENT: text[e["start"] : e["end"]],
                        TYPE: label_caption(e["label"], config),
                        "Позиция": f"{e['start']}–{e['end']}",
                    }
                    for e in final["entities"]
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
    with st.expander("Запись в формате JSONL"):
        st.json(record, expanded=True)
    st.download_button(
        "Скачать JSONL",
        json.dumps(record, ensure_ascii=False) + "\n",
        file_name="demo.jsonl",
        mime="application/x-ndjson",
    )
    st.caption(
        "Тот же формат выгружает раздел «Экспорт» для целого проекта. Чтобы попробовать ещё раз, "
        "выберите другой пример или измените текст."
    )


@st.cache_data(ttl=15, show_spinner=False)
def model_status(base_url: str, model: str) -> tuple[bool, str]:
    """Ask the OpenAI-compatible server for /models; cached briefly to keep the UI fast."""
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY") or ""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        response = httpx.get(f"{base_url}/models", headers=headers, timeout=3.0)
        response.raise_for_status()
        ids = [entry.get("id") for entry in response.json().get("data", [])]
    except (httpx.HTTPError, ValueError, AttributeError) as exc:
        return False, (
            f"Сервер модели недоступен ({type(exc).__name__}). Подсказки не придут, "
            "но размечать вручную можно."
        )
    if ids and model not in ids:
        return False, f"Сервер работает, но модели {model} в нём пока нет. Дождитесь её загрузки."
    return True, "Модель готова давать подсказки."


def sidebar(has_projects: bool) -> str:
    with st.sidebar:
        st.markdown("### Annotation Lab")
        st.caption("Разметка текстов с подсказками LLM")
        names = list(PAGES)
        page = st.radio(
            "Раздел",
            names,
            index=0,
            captions=list(PAGES.values()),
            key="page",
        )
        st.divider()
        try:
            settings = load_llm_settings()
        except ValueError:
            st.warning("Модель не настроена: задайте OPENAI_BASE_URL и OPENAI_MODEL.")
        else:
            ok, message = model_status(settings.base_url, settings.model)
            (st.success if ok else st.error)(f"**{settings.model}**  \n{message}")
            st.caption(f"API: {settings.base_url}")
        with st.expander("Как пользоваться", expanded=True):
            st.markdown(
                "1. **Быстрое демо** — проверьте один текст и посмотрите, как модель помогает.\n"
                "2. **Разметка** — войдите под своим именем и размечайте очередь проекта. "
                "Каждый текст получают два разных человека.\n"
                "3. **Разногласия** — арбитр решает спорные тексты.\n"
                "4. **Статистика** — согласие людей (κ Коэна) и качество подсказок.\n"
                "5. **Экспорт** — готовый датасет в JSONL, CSV, Parquet или CoNLL.\n\n"
                "Свои тексты загружаются в «Проекты и данные», подсказки для всего проекта — "
                "в «Предразметке»."
            )
    return page


def main() -> None:
    configure_logging()
    st.set_page_config(
        page_title="Annotation Lab — разметка с подсказками LLM", page_icon="✍️", layout="wide"
    )
    st.markdown(
        """<style>
        [data-testid="stMainBlockContainer"] {max-width: 64rem; padding-top: 3rem;}
        [data-testid="stMainBlockContainer"] h1 {font-size: clamp(1.6rem, 3.2vw, 2.25rem); line-height: 1.18;}
        [data-testid="stMainBlockContainer"] h2, [data-testid="stMainBlockContainer"] h3 {line-height: 1.25; overflow-wrap: anywhere;}
        [data-testid="stText"] pre {white-space: pre-wrap; overflow-wrap: anywhere;}
        [data-testid="stMetricLabel"] p {white-space: normal; overflow-wrap: anywhere;}
        /* Streamlit places the row toolbar 44px above the data grid. */
        [data-testid="stElementContainer"]:has([data-testid="stDataFrame"]) {padding-top: 2.75rem;}
        @media (max-width: 640px) {
            [data-testid="stMainBlockContainer"] {padding: 4rem 1rem 2rem;}
            [data-testid="stMainBlockContainer"] h2, [data-testid="stMainBlockContainer"] h3 {font-size: 1.25rem;}
        }
        [data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
        .stApp h1 {letter-spacing: -.04em;}
        </style>""",
        unsafe_allow_html=True,
    )
    db_path = str(Path(os.getenv("LABEL_DB", "data/annotations.sqlite3")).expanduser().resolve())
    try:
        store = Store(db_path)
    except (OSError, sqlite3.Error) as exc:
        st.error(f"Не удалось открыть базу данных: {exc}")
        st.stop()
    projects = store.list_projects()
    page = sidebar(bool(projects))
    if page == DEMO_PAGE:
        _pause_all_workspaces()
        demo_page()
        return
    st.title(page, anchor=False)
    if PAGES[page]:
        st.caption(PAGES[page])
    if page in PAGE_GUIDES:
        st.info(PAGE_GUIDES[page])
    config = None
    if projects:
        selected = project_selector(store, projects, page)
        config = store.get_project(selected) if selected else None
    if config is not None and config.demo:
        if config.project_id in {"demo-news20", "demo-news20-topics"}:
            st.caption(
                "Подсказки сохранены из прогона Qwen. Ответы разметчиков подготовлены для показа согласия и арбитража. Время их работы не измерялось."
            )
        elif config.project_id in {"demo-classification", "demo-ner-types"}:
            st.caption(
                "Подсказки, ответы demo-A и demo-B и время разметки — учебные примеры для показа статистики и арбитража."
            )
    username = st.session_state.get("username")
    if page == "Разметка":
        username = _login(store)
    if notice := st.session_state.pop("notice", None):
        st.success(notice)
    context = (config.project_id if config else None, username, page)
    previous = st.session_state.get("active_context")
    if context != previous:
        _pause_all_workspaces()
        st.session_state["active_context"] = context
    if page == "Проекты и данные":
        projects_page(store, config)
        return
    if config is None:
        if not projects:  # Otherwise the task switch has already said what is missing.
            st.info("Создайте проект в разделе «Проекты и данные», чтобы начать работу.")
        return
    if page == "Разметка" and username is None:
        return
    try:
        if page == "Разметка":
            assert username is not None  # _login() returned a name or the page stopped above
            annotation_page(store, config, username)
        elif page == "Разногласия":
            disagreements_page(store, config, username)
        elif page == "Статистика":
            stats_page(store, config)
        elif page == "Экспорт":
            export_page(store, config)
        elif page == "Предразметка":
            prelabel_page(store, config, db_path)
    except (ValueError, OSError) as exc:
        st.error(f"Операция не выполнена: {exc}")


if __name__ == "__main__":
    main()
