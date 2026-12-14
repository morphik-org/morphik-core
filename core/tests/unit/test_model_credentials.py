import importlib.util
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from core.logging_config import _strip_access_query
from core.model_credentials import public_config, public_url, resolve_selection


def provider():
    return SimpleNamespace(
        provider="openai", config_data={"apiKey": "private-marker", "baseUrl": "https://example.org/v1"}
    )


def custom(config):
    entry = {"id": "m1", "provider": "openai", "config": config}
    return SimpleNamespace(
        provider="custom", config_data={"models": [entry]}, created_at=datetime.now(UTC), updated_at=datetime.now(UTC)
    )


def test_public_config_drops_secrets_recursively():
    config = {
        "model": "example",
        "max_tokens": 120,
        "apiKey": "private-marker",
        "extra_headers": {"Authorization": "private-marker"},
        "routes": [{"api-key": "private-marker", "clientSecret": "private-marker", "temperature": 0.3}],
        "api_base": "https://user:private-marker@example.org/v1",
        "baseUrl": "https://example.org/?token=private-marker",
    }
    assert public_config(config) == {"model": "example", "max_tokens": 120, "routes": [{"temperature": 0.3}]}
    assert public_url("http://localhost:8000/v1")
    assert not public_url("https://example.org/#private-marker")
    assert "apiKey" in config


def test_saved_provider_cannot_be_redirected_by_request_or_saved_model():
    selection = {"model": "gpt-example", "saved_provider": "openai"}
    resolved = resolve_selection(selection, [provider()])
    assert resolved == {"model": "gpt-example", "api_key": "private-marker", "api_base": "https://example.org/v1"}
    assert "api_key" not in selection
    for override in ({"api_base": "https://other.example"}, {"model": "groq/x"}, {"extra_headers": {}}):
        with pytest.raises(HTTPException):
            resolve_selection({**selection, **override}, [provider()])
    with pytest.raises(HTTPException):
        resolve_selection(
            {"saved_model_id": "m1"}, [custom({"model": "gpt-x", "base_url": "https://other.example"}), provider()]
        )
    with pytest.raises(HTTPException):
        resolve_selection({"saved_model_id": "m1"}, [])


@pytest.fixture
def routes(monkeypatch):
    # Exercise the real route functions without starting external services.
    monkeypatch.setenv("POSTGRES_URI", "postgresql://127.0.0.1:1/unused")
    db = AsyncMock()
    monkeypatch.setitem(sys.modules, "core.services_init", SimpleNamespace(document_service=SimpleNamespace(db=db)))
    path = Path(__file__).parents[2] / "routes" / "models.py"
    spec = importlib.util.spec_from_file_location("isolated_models_router", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "get_settings", lambda: SimpleNamespace(bypass_auth_mode=False))
    return module, db, SimpleNamespace(user_id="user", app_id="app")


async def test_registered_model_uses_server_settings_only(routes, monkeypatch):
    module, db, auth = routes
    config = {"model_name": "gpt-example", "api_key": "private-marker"}
    settings = SimpleNamespace(REGISTERED_MODELS={"chat": config, "embedding": config})
    monkeypatch.setattr(module, "get_settings", lambda: settings)
    selection = {"registered_model": "chat"}
    assert await module.resolve_model_config(selection, auth) == {**config, "model": "gpt-example"}
    for invalid in (
        {"api_base": "https://other.example"},
        {"registered_model": "missing"},
        {"registered_model": "embedding"},
    ):
        with pytest.raises(HTTPException):
            await module.resolve_model_config({**selection, **invalid}, auth)
    db.get_model_configs.assert_not_awaited()


async def test_legacy_model_resolves_only_inside_scope(routes):
    module, db, auth = routes
    db.get_model_configs.return_value = [custom({"model": "gpt-example", "api_key": "private-marker"})]
    listing = await module.list_custom_models(auth)
    assert listing[0].config == {"model": "gpt-example"}
    assert listing[0].supports_saved_model_id
    config = await module.resolve_model_config({"saved_model_id": "m1"}, auth)
    db.get_model_configs.assert_called_with(user_id="user", app_id="app")
    assert config["api_key"] == "private-marker"
    with pytest.raises(HTTPException):
        await module.resolve_model_config({"saved_model_id": "m1", "api_base": "https://other.example"}, auth)
    assert await module.resolve_model_config({"temperature": 0.5}, auth) == {"temperature": 0.5}
    auth.app_id = None
    with pytest.raises(HTTPException):
        await module.resolve_model_config({"saved_model_id": "m1"}, auth)


async def test_new_models_reject_keys_and_provider_errors_are_safe(routes, caplog):
    module, db, auth = routes
    req = module.SaveModelRequest(name="model", provider="openai", config={"api_key": "private-marker"})
    with pytest.raises(HTTPException) as error:
        await module.save_model(req, auth)
    assert error.value.status_code == 400
    db.store_model_config.assert_not_awaited()
    db.get_model_configs.return_value = [provider()]
    listed = await module.list_api_keys(auth)
    assert listed["openai"]["configured"] and listed["openai"]["apiKey"] == "***"
    req = module.SaveApiKeyRequest(provider="openai", api_key="***")
    with pytest.raises(HTTPException):
        await module.save_api_key(req, auth)
    db.get_model_configs.side_effect = RuntimeError("private-marker")
    req.api_key = "private-marker"
    with pytest.raises(HTTPException) as error:
        await module.save_api_key(req, auth)
    assert "private-marker" not in str(error.value) + caplog.text


def test_access_logging_preserves_path_without_oauth_parameters():
    args = ("localhost", "GET", "/callback?code=private-marker&state=marker", "1.1", 200)
    record = logging.LogRecord("uvicorn.access", logging.INFO, "", 1, "%s %s %s %s %s", args, None)
    assert _strip_access_query(record)
    assert record.getMessage() == "localhost GET /callback 1.1 200"


async def test_completion_uses_saved_key_without_exposing_provider_error(monkeypatch, caplog):
    from core.completion import litellm_completion as completion

    client = object.__new__(completion.LiteLLMCompletionModel)
    client.model_config = {"model_name": "gpt-example", "api_key": "private-marker"}
    call = AsyncMock(side_effect=RuntimeError("private-marker"))
    monkeypatch.setattr(completion.litellm, "acompletion", call)
    request = completion.CompletionRequest(
        query="test", context_chunks=[], llm_config={"api_base": "https://other.example"}
    )
    with pytest.raises(ValueError, match="generation options"):
        await client.complete(request)
    call.assert_not_called()
    request.llm_config = {"temperature": 0.2}
    with pytest.raises(ValueError, match="Provider call failed") as caught:
        await client.complete(request)
    assert call.await_args.kwargs["api_key"] == "private-marker"
    assert "private-marker" not in caplog.text + str(caught.value)
    request.llm_config = {"model_name": "gpt-another", "api_base": "https://other.example"}
    with pytest.raises(ValueError, match="Provider call failed"):
        await client.complete(request)
    assert "api_key" not in call.await_args.kwargs
