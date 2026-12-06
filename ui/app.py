"""Interactive annotation workspace; run with ``streamlit run ui/app.py``.

Project hints run in a background worker. The single-text demo requests a hint
from the configured HTTP model and keeps the result in the current session.
"""

from __future__ import annotations

import inspect
import io
import itertools
import json
import os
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

from annotator.config import ProjectConfig, load_llm_settings, load_project, validate_label
from annotator.db import Store
from annotator.exporters import export_data, export_rows
from annotator.importers import parse_records, read_records
from annotator.logging_config import configure_logging
from annotator.prelabel import MAX_INPUT_CHARS, OpenAIChatClient, predict_label
from annotator.reports import build_report

DEMO_PAGE = "Быстрое демо"
PAGES = {
    DEMO_PAGE: "один текст: подсказка модели → ваша проверка",
    "Разметка": "очередь текстов проекта для двух аннотаторов",
    "Разногласия": "арбитр выбирает итог, если ответы разошлись",
    "Статистика": "прогресс, κ Коэна, время, сравнение с моделью",
    "Экспорт": "JSONL · CSV · Parquet · CoNLL",
    "Предразметка": "подсказки модели сразу для всего проекта",
    "Проекты и данные": "создать проект и загрузить тексты",
}
COLORS = ["#e0e7ff", "#dcfce7", "#fef3c7", "#ffe4e6", "#cffafe", "#f3e8ff"]
annotation_style.LABEL_OPACITY = 0.85
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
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


def label_caption(label: str) -> str:
    help_text = LABEL_HELP.get(label)
    return f"{label} — {help_text}" if help_text else label


def parse_import(raw: bytes, filename: str) -> list[dict[str, Any]]:
    """Read UTF-8 JSONL/CSV without evaluating user-provided expressions."""
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("Файл должен быть не больше 25 МБ. Большие файлы импортируйте через CLI.")
    with io.StringIO(raw.decode("utf-8-sig"), newline="") as stream:
        records = parse_records(stream, filename)
    if not records:
        raise ValueError("Файл не содержит элементов.")
    for number, record in enumerate(records, start=1):
        if not isinstance(record.get("text"), str) or not record["text"].strip():
            raise ValueError(f"Элемент {number}: text должен быть непустой строкой.")
    return records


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


def preview_parts(text: str, entities: list[dict[str, Any]], labels: list[str]) -> list[Any]:
    """Split validated spans for annotated_text, which HTML-escapes each part."""
    result: list[Any] = []
    cursor = 0
    for entity in sorted(entities, key=lambda e: (e["start"], e["end"])):
        start, end, label = entity["start"], entity["end"], entity["label"]
        if cursor < start:
            result.append(text[cursor:start])
        result.append(
            (
                text[start:end],
                label,
                COLORS[labels.index(label) % len(COLORS)],
                "#17212b",
            )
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


def label_legend(labels: list[str]) -> None:
    annotated_text(
        *[
            part
            for label in labels
            for part in (
                (
                    LABEL_HELP.get(label, label),
                    label,
                    COLORS[labels.index(label) % len(COLORS)],
                    "#17212b",
                ),
                " ",
            )
        ]
    )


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


def _login(store: Store) -> str | None:
    username = st.session_state.get("username")
    if username:
        st.write(f"Аннотатор: **{username}**")
        if st.button("Завершить работу", use_container_width=True):
            _logout(store)
            st.rerun()
        return username
    with st.form("login"):
        name = st.text_input("Имя аннотатора", max_chars=64, placeholder="Например, anna")
        submit = st.form_submit_button("Начать работу", type="primary", use_container_width=True)
    if submit:
        name = name.strip()
        if not name or name.casefold() in {"model", "arbitrator"}:
            st.error("Введите имя, отличное от model и arbitrator.")
        else:
            st.session_state["username"] = name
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
                required=True,
                help=", ".join(label_caption(label) for label in config.labels),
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


def _show_ner_help(labels: list[str]) -> None:
    label_legend(labels)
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
                st.write(hint["label"]["label"])
            else:
                annotated_text(
                    *preview_parts(item["text"], hint["label"]["entities"], config.labels)
                )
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
        _show_ner_help(config.labels)
    with st.form(f"form:{widget_key}"):
        if config.task == "classification":
            current = work["draft"].get("label")
            chosen = st.radio(
                "Ваша метка",
                config.labels,
                index=config.labels.index(current) if current in config.labels else None,
                format_func=label_caption,
                key=f"{widget_key}:label",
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
            annotated_text(*preview_parts(item["text"], preview["entities"], config.labels))
        except (ValueError, TypeError, KeyError):
            st.caption("Предпросмотр появится после ввода корректных границ и типов сущностей.")


def disagreements_page(store: Store, config: ProjectConfig, username: str) -> None:
    st.subheader("Разногласия и арбитраж")
    st.caption(
        "Арбитраж сохраняет отдельное итоговое решение. Исходные ответы обоих аннотаторов остаются в базе и метриках."
    )
    disputes = store.disagreements(config.project_id)
    if not disputes:
        st.success("Нет неразрешённых разногласий среди текстов с двумя ответами.")
        return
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
                st.write(response["label"]["label"])
            else:
                annotated_text(
                    *preview_parts(item["text"], response["label"]["entities"], config.labels)
                )
    key = f"arb:{config.project_id}:{username}:{selected}"
    if config.task == "ner":
        _show_ner_help(config.labels)
    with st.form(f"{key}:form"):
        arbitrator = st.text_input("Имя арбитра", value=username, key=f"{key}:name")
        if config.task == "classification":
            label = st.radio(
                "Итоговая метка",
                config.labels,
                index=None,
                format_func=label_caption,
                key=f"{key}:label",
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
            store.adjudicate(selected, arbitrator.strip(), payload)
            _save_notice("Решение арбитра сохранено.")
            st.rerun()
        except (ValueError, TypeError, KeyError) as exc:
            st.error(str(exc))


def news20_comparison(store: Store, project_id: str) -> None:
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
                r["annotator"]: r["label"]["label"] for r in rows if r["source"] == "human"
            }
            model = next((r["label"]["label"] for r in rows if r["source"] == "model"), "—")
            decision = next((r for r in rows if r["source"] == "adjudication"), None)
            final = "—"
            if decision:
                status = f"Решение арбитра · {decision['annotator']}"
                final = decision["label"]["label"]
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
    if config.demo and config.project_id == "demo-news20" and config.task == "classification":
        news20_comparison(store, config.project_id)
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
    export_key = f"export:{config.project_id}:{fmt}:{policy}"
    if st.button("Подготовить экспорт", type="primary"):
        try:
            with tempfile.TemporaryDirectory(prefix="annotation-export-") as tmp:
                path = Path(tmp) / f"{config.project_id}.{fmt}"
                count = export_data(store, config.project_id, path, format=fmt, policy=policy)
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
    st.subheader("Модель предлагает — человек решает")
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
            "Файл данных", type=["jsonl", "csv"], key=f"data:{selected.project_id}"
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


def _show_suggestion(config: ProjectConfig, text: str, suggestion: dict[str, Any]) -> None:
    if config.task == "classification":
        st.markdown(f"Модель предлагает тему: **{label_caption(suggestion['label'])}**")
    elif suggestion["entities"]:
        st.markdown(f"Модель нашла фрагментов: **{len(suggestion['entities'])}**")
        annotated_text(*preview_parts(text, suggestion["entities"], config.labels))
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
        return f"Вы исправили тему: {suggestion['label']} → {final['label']}."
    before = {(e["start"], e["end"], e["label"]) for e in suggestion["entities"]}
    after = {(e["start"], e["end"], e["label"]) for e in final["entities"]}
    return (
        f"Вы исправили подсказку: добавлено {len(after - before)}, "
        f"удалено или изменено {len(before - after)} фрагментов."
    )


def demo_page() -> None:
    st.header("Модель предлагает — человек решает", anchor=False)
    st.markdown(
        "Попробуйте весь цикл на одном тексте: **выберите текст → получите подсказку модели → "
        "проверьте и исправьте → скачайте результат**. Демо ничего не записывает в базу; "
        "совместная работа двух аннотаторов — в разделе «Разметка»."
    )

    st.subheader("Шаг 1. Выберите задачу и текст", anchor=False)
    task = st.radio("Задача", [TASK_CLASSIFICATION, TASK_NER], horizontal=True)
    news = task == TASK_CLASSIFICATION
    name = "news" if news else "ner"
    config = load_project(ROOT / "project" / f"{name}.yaml")
    st.caption(
        "Модель выбирает одну тему для всего текста."
        if news
        else "Модель отмечает в тексте людей, организации, места и другие имена собственные."
    )
    label_legend(config.labels)
    examples, languages = demo_examples(name)
    selected = st.selectbox(
        "Пример текста",
        list(examples),
        key=f"demo-example:{name}",
        format_func=lambda title: title if title == OWN_TEXT else f"{languages[title]} · {title}",
        help="Есть короткие и длинные примеры на русском (RU) и английском (EN). Любой текст можно отредактировать.",
    )
    text = st.text_area(
        "Текст для разметки",
        value=examples[selected],
        key=f"demo-text:{name}:{selected}",
        max_chars=MAX_INPUT_CHARS,
        height=96 if len(examples[selected]) < 200 else 280,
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
        model = None
        seconds = None
        try:
            client = OpenAIChatClient()
            started = time.monotonic()
            with st.spinner("Модель читает текст… На CPU это занимает несколько секунд."):
                suggestion = predict_label(config, text, client)
            seconds = time.monotonic() - started
            model = client.model
        except (ValueError, TypeError, OSError, httpx.HTTPError) as exc:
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
            _show_suggestion(config, text, suggestion)
            st.caption(f"{state['model']} · ответ за {state.get('seconds') or 0:.1f} с")

    st.subheader("Шаг 3. Проверьте и исправьте", anchor=False)
    if "confirmed" not in state:
        if news:
            choice = st.radio(
                "Ваша метка",
                config.labels,
                index=config.labels.index(suggestion["label"]) if suggestion is not None else None,
                format_func=label_caption,
                key=f"demo-choice:{state['revision']}",
            )
        else:
            _show_ner_help(config.labels)
            edited = _ner_editor(
                config, text, suggestion or {}, f"demo-entities:{state['revision']}"
            )
            try:
                preview = validate_label(config, text, editor_payload(edited, text))
                st.caption("Так разметка будет выглядеть после подтверждения:")
                annotated_text(*preview_parts(text, preview["entities"], config.labels))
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
        "label": final,
        "accepted_without_changes": suggestion == final,
    }
    if not news and final["entities"]:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        FRAGMENT: text[e["start"] : e["end"]],
                        TYPE: label_caption(e["label"]),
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
        with st.expander("Как пользоваться", expanded=not has_projects):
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
    st.caption(PAGES[page])
    config = None
    if projects:
        names = {row["project_id"]: row["name"] for row in projects}
        ids = list(names)
        index = ids.index("news-cpu") if "news-cpu" in names else 0
        selected: str = st.selectbox(
            "Проект", ids, index=index, format_func=lambda pid: names[pid], key="project_selector"
        )
        config = store.get_project(selected)
        if config.demo:
            if config.project_id == "demo-news20":
                st.caption(
                    "Подсказки сохранены из прогона Qwen. Ответы разметчиков подготовлены для показа согласия и арбитража. Время их работы не измерялось."
                )
            elif config.project_id in {"demo-classification", "demo-ner"}:
                st.caption(
                    "Подсказки, ответы demo-A и demo-B и время разметки — учебные примеры для показа статистики и арбитража."
                )
    username = st.session_state.get("username")
    if page in {"Разметка", "Разногласия"}:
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
        st.info("Создайте проект в разделе «Проекты и данные», чтобы начать работу.")
        return
    if page in {"Разметка", "Разногласия"} and username is None:
        return
    try:
        if page == "Разметка":
            assert username is not None  # _login() returned a name or the page stopped above
            annotation_page(store, config, username)
        elif page == "Разногласия":
            assert username is not None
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
