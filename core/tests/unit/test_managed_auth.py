import asyncio
import sys
from time import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import jwt
import pytest
from fastapi import HTTPException

import core.auth_utils as auth
from core.config import _validate_managed_auth

OLD = "old-signing-key-for-tests-only-123456"
NEW = "new-signing-key-for-tests-only-654321"
ADMIN = "administration-key-for-tests-only-654321"


@pytest.fixture
def managed(monkeypatch):
    settings = SimpleNamespace(
        JWT_SECRET_KEY=NEW,
        LEGACY_APP_JWT_SECRET_KEY=OLD,
        SESSION_SECRET_KEY="s" * 40,
        ADMIN_SERVICE_SECRET=ADMIN,
        MORPHIK_MANAGED_AUTH="hosted",
        JWT_ALGORITHM="HS256",
        bypass_auth_mode=False,
        LOCAL_URI_PASSWORD=None,
        REQUIRE_APP_ID_IN_TOKEN=False,
    )
    _validate_managed_auth(settings)
    monkeypatch.setattr(auth, "settings", settings)
    return settings


def issue(key=OLD, **claims):
    payload = {"user_id": "u", "app_id": "a", "token_version": 2, "exp": int(time()) + 1000}
    return jwt.encode({**payload, **claims}, key, algorithm="HS256")


def verify(token):
    state = SimpleNamespace(
        redis_pool=SimpleNamespace(get=AsyncMock(return_value=None), set=AsyncMock(), delete=AsyncMock())
    )
    return asyncio.run(auth.verify_token(SimpleNamespace(app=SimpleNamespace(state=state)), "Bearer " + token))


def test_exact_registration_and_current_signature(managed, monkeypatch):
    original = issue()
    row = {"token_version": 2, "uri": f"morphik://test:{original}@host"}
    lookup = AsyncMock(return_value=row)
    monkeypatch.setitem(
        sys.modules, "core.services_init", SimpleNamespace(database=SimpleNamespace(get_app_record=lookup))
    )
    assert verify(original).app_id == "a"
    lookup.assert_awaited_once_with("a")
    assert verify(issue(NEW)).app_id == "a"
    for bad in (issue(user_id="changed"), issue(exp=1), issue(app_id=None), issue(NEW, app_id=None)):
        with pytest.raises(HTTPException) as err:
            verify(bad)
        assert err.value.status_code == 401
    for replacement in (None, {**row, "uri": None}, {**row, "token_version": 3}):
        lookup.return_value = replacement
        with pytest.raises(HTTPException) as err:
            verify(original)
        assert err.value.status_code == 401


def test_manage_with_service_secret_only(managed):
    assert auth._validate_admin_secret(ADMIN)
    for value in (None, OLD, NEW, issue(), issue(NEW)):
        with pytest.raises(HTTPException) as err:
            auth._validate_admin_secret(value)
        assert err.value.status_code == 403


@pytest.mark.parametrize(
    "name,value",
    [
        ("JWT_SECRET_KEY", OLD),
        ("JWT_SECRET_KEY", "short"),
        ("ADMIN_SERVICE_SECRET", None),
        ("ADMIN_SERVICE_SECRET", NEW),
        ("SESSION_SECRET_KEY", OLD),
        ("LOCAL_URI_PASSWORD", "local"),
        ("bypass_auth_mode", True),
        ("MORPHIK_MANAGED_AUTH", None),
    ],
)
def test_invalid_settings(managed, name, value):
    setattr(managed, name, value)
    with pytest.raises(ValueError):
        _validate_managed_auth(managed)
