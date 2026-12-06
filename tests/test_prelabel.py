"""Model prelabeling and structured logging tests using respx HTTP mocks."""

from __future__ import annotations

import json
import logging

import httpx
import pytest
import respx

import annotator.prelabel as worker
from annotator.config import ProjectConfig, load_llm_settings, validate_label
from annotator.db import Store
from annotator.logging_config import JsonFormatter


@pytest.fixture
def config() -> ProjectConfig:
    return ProjectConfig(
        project_id="news",
        name="News",
        task="classification",
        labels=["World", "Sports"],
        instruction="Choose a news topic.",
    )


@pytest.fixture
def store(tmp_path, config: ProjectConfig) -> Store:
    result = Store(tmp_path / "annotations.sqlite3")
    result.init_project(config)
    return result


def _chat_response(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_json_accepts_single_object_and_fence() -> None:
    assert worker.parse_json_response(' {"entities": []} ') == {"entities": []}
    assert worker.parse_json_response('```json\n{"label":"World"}\n```') == {"label": "World"}


@pytest.mark.parametrize(
    "value",
    [
        '{"label":"World"} {"label":"Sports"}',
        '[{"label":"World"}]',
        '{"label":"World","label":"Sports"}',
        '{"score":NaN}',
        'Here is the result: {"label":"Sports"}',
    ],
)
def test_json_rejects_ambiguous_or_nonjson_responses(value: str) -> None:
    with pytest.raises(ValueError):
        worker.parse_json_response(value)


def test_cache_tracks_prompt_model_and_text(config: ProjectConfig, llm_env: None) -> None:
    settings = load_llm_settings()
    original = worker.cache_key(config, "text", settings)
    assert original != worker.cache_key(config, "text ", settings)
    for changed in (
        {"model": "qwen2.5:3b"},
        {"base_url": "http://other-provider.test/v1"},
        {"json_mode": False},
        {"max_tokens": 10},
    ):
        assert original != worker.cache_key(config, "text", settings.model_copy(update=changed))
    assert original != worker.cache_key(config, "text", settings, variant=1)
    changed = config.model_copy(update={"model_instruction": "Use a different taxonomy."})
    assert original != worker.cache_key(changed, "text", settings)
    changed = config.model_copy(update={"prompt_version": "v2"})
    assert original != worker.cache_key(changed, "text", settings)


def test_env_settings_switch_provider_without_code_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8080/v1/")
    monkeypatch.setenv("OPENAI_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-demo")
    settings = load_llm_settings()
    assert settings.base_url == "http://localhost:8080/v1"
    assert settings.model == "Qwen/Qwen2.5-1.5B-Instruct"
    assert settings.api_key == "sk-demo"


def test_unicode_ner_alignment_preserves_offsets() -> None:
    cfg = ProjectConfig(
        project_id="ner", name="NER", task="ner", labels=["PER"], instruction="Find people"
    )
    text = "🙂 Анна здесь."
    label = worker.align_entities(cfg, text, {"entities": [{"text": "Анна", "label": "PER"}]})
    assert label == {"entities": [{"start": 2, "end": 6, "label": "PER"}]}
    assert validate_label(cfg, text, label) == label


@respx.mock
def test_prediction_validates_and_reuses_cache(
    store: Store, config: ProjectConfig, llm_env: None
) -> None:
    route = respx.post("http://llm.test/v1/chat/completions").mock(
        return_value=_chat_response('{"label":"Sports"}')
    )
    client = worker.OpenAIChatClient()
    assert worker._predict(store, config, "A team wins.", client, 0) == (
        {"label": {"label": "Sports"}, "alternatives": []},
        False,
    )
    assert worker._predict(store, config, "A team wins.", client, 0) == (
        {"label": {"label": "Sports"}, "alternatives": []},
        True,
    )
    assert route.call_count == 1
    sent_payload = json.loads(route.calls[0].request.content.decode("utf-8"))
    assert sent_payload["model"] == "qwen2.5:1.5b"
    assert route.calls[0].request.headers["authorization"] == "Bearer test-key"


@respx.mock
def test_invalid_cache_does_not_bypass_validation(
    store: Store, config: ProjectConfig, llm_env: None
) -> None:
    respx.post("http://llm.test/v1/chat/completions").mock(
        return_value=_chat_response('{"label":"Sports"}')
    )
    client = worker.OpenAIChatClient()
    key = worker.cache_key(config, "A team wins.", client.settings)
    store.cache_put(key, {"label": {"label": "INVALID"}, "alternatives": []})
    assert worker._predict(store, config, "A team wins.", client, 0) == (
        {"label": {"label": "Sports"}, "alternatives": []},
        False,
    )


@respx.mock
def test_malformed_output_retries_are_bounded(
    store: Store, config: ProjectConfig, llm_env: None
) -> None:
    route = respx.post("http://llm.test/v1/chat/completions").mock(
        return_value=_chat_response('{"label":"Unknown"}')
    )
    client = worker.OpenAIChatClient()
    with pytest.raises(ValueError, match="after 3 attempts"):
        worker._predict(store, config, "example", client, 0)
    assert route.call_count == 3
    assert store.cache_get(worker.cache_key(config, "example", client.settings)) is None


@respx.mock
def test_json_mode_400_falls_back_without_response_format(llm_env: None) -> None:
    route = respx.post("http://llm.test/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(400, json={"error": "response_format unsupported"}),
            _chat_response('{"label":"World"}'),
        ]
    )
    client = worker.OpenAIChatClient()
    assert client.generate([{"role": "user", "content": "hi"}]) == '{"label":"World"}'
    assert route.call_count == 2
    first_body = json.loads(route.calls[0].request.content.decode("utf-8"))
    second_body = json.loads(route.calls[1].request.content.decode("utf-8"))
    assert "response_format" in first_body
    assert "response_format" not in second_body


def test_project_lock_excludes_second_worker_and_releases(store: Store) -> None:
    with (
        worker.project_lock(store, "news"),
        pytest.raises(RuntimeError, match="already running"),
        worker.project_lock(store, "news"),
    ):
        pass
    with worker.project_lock(store, "news"):
        pass


@respx.mock
def test_queue_errors_are_not_fake_labels(store: Store, llm_env: None) -> None:
    respx.post("http://llm.test/v1/chat/completions").mock(return_value=_chat_response("not JSON"))
    store.import_items("news", [{"text": "x"}, {"text": "y"}])
    result = worker.prelabel(store, "news")
    assert result["status"] == "completed_with_errors"
    assert len(result["errors"]) == 2
    assert result["succeeded"] == 0
    assert len(store.pending_model_items("news")) == 2
    assert json.loads(worker.status_path(store, "news").read_text())["processed"] == 2


@respx.mock
def test_hidden_group_stays_hidden_and_active_selection_uses_disagreement(
    store: Store, llm_env: None
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        system = body["messages"][0]["content"]
        return _chat_response(
            '{"label":"World"}' if "Independently reconsider" in system else '{"label":"Sports"}'
        )

    respx.post("http://llm.test/v1/chat/completions").mock(side_effect=handler)
    store.import_items("news", [{"text": "x"}, {"text": "y"}], experiment=True)
    pending = store.pending_model_items("news")
    result = worker.prelabel(store, "news", active=True)
    assert result["succeeded"] == 2
    assert not result["errors"]
    for item in pending:
        hint = store.get_hint(item["id"])
        if item["condition"] == "without_hint":
            assert hint is None
        else:
            assert hint is not None
            assert hint["label"] == {"label": "Sports"}
            assert hint["uncertainty"] == 1.0
    assert worker.prelabel(store, "news")["total"] == 0


@respx.mock
def test_zero_limit_does_not_call_api(store: Store, llm_env: None) -> None:
    route = respx.post("http://llm.test/v1/chat/completions").mock(
        return_value=_chat_response('{"label":"Sports"}')
    )
    store.import_items("news", [{"text": "x"}])
    assert worker.prelabel(store, "news", limit=0)["succeeded"] == 0
    assert route.call_count == 0


def test_bad_limit_rejected(store: Store) -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        worker.prelabel(store, "news", limit=-1)


@respx.mock
def test_ner_prediction_via_http(store: Store, llm_env: None) -> None:
    cfg = ProjectConfig(
        project_id="ner", name="NER", task="ner", labels=["PER"], instruction="People"
    )
    respx.post("http://llm.test/v1/chat/completions").mock(
        return_value=_chat_response('{"entities": [{"text": "Ann", "label": "PER"}]}')
    )
    client = worker.OpenAIChatClient()
    assert worker._predict(store, cfg, "Ann arrived.", client, 0)[0]["label"] == {
        "entities": [{"start": 0, "end": 3, "label": "PER"}]
    }


def test_json_log_formatter_outputs_structured_json() -> None:
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="annotator.prelabel",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Saved model annotation",
        args=(),
        exc_info=None,
    )
    record.event = "model_annotation_saved"
    record.item_id = 42
    parsed = json.loads(formatter.format(record))
    assert parsed["level"] == "INFO"
    assert parsed["logger"] == "annotator.prelabel"
    assert parsed["message"] == "Saved model annotation"
    assert parsed["event"] == "model_annotation_saved"
    assert parsed["item_id"] == 42
    assert "timestamp" in parsed
