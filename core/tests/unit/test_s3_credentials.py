from pathlib import Path
from unittest.mock import patch

import pytest
from botocore.exceptions import ClientError

from core import config
from core.storage.s3_storage import S3Storage


@pytest.fixture
def storage_env(monkeypatch, tmp_path):
    source = Path(__file__).resolve().parents[3] / "morphik.toml"
    settings = source.read_text().replace(
        '[storage]\nprovider = "local"',
        '[storage]\nprovider = "aws-s3"\nregion = "us-east-2"\nbucket_name = "test-files"',
    )
    (tmp_path / "morphik.toml").write_text(settings)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "load_local_env", lambda **kwargs: None)
    monkeypatch.setenv("POSTGRES_URI", "postgresql://localhost/test")
    monkeypatch.setenv("JWT_SECRET_KEY", "storage-unit-test")
    for name in ("AWS_ACCESS_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    config.get_settings.cache_clear()
    yield
    config.get_settings.cache_clear()


@pytest.mark.parametrize("use_sdk_environment", [False, True])
def test_sdk_selects_and_refreshes_credentials(storage_env, monkeypatch, use_sdk_environment):
    if use_sdk_environment:
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-id")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
        monkeypatch.setenv("AWS_SESSION_TOKEN", "test-session")
    settings = config.get_settings()
    assert settings.S3_BUCKET == "test-files"
    with patch("boto3.client") as client:
        S3Storage(settings.AWS_ACCESS_KEY, settings.AWS_SECRET_ACCESS_KEY, region_name=settings.AWS_REGION)
    assert client.call_args.kwargs["region_name"] == "us-east-2"
    assert set(client.call_args.kwargs) == {"region_name", "config"}


def test_legacy_credentials_remain_supported(storage_env, monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY", "test-id")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    settings = config.get_settings()
    with patch("boto3.client") as client:
        S3Storage(settings.AWS_ACCESS_KEY, settings.AWS_SECRET_ACCESS_KEY)
    assert client.call_args.kwargs["aws_access_key_id"] == "test-id"
    assert client.call_args.kwargs["aws_secret_access_key"] == "test-secret"


@pytest.mark.parametrize("key", ["AWS_ACCESS_KEY", "AWS_SECRET_ACCESS_KEY"])
def test_partial_legacy_credentials_do_not_fall_back_to_a_role(storage_env, monkeypatch, key):
    monkeypatch.setenv(key, "test")
    with pytest.raises(ValueError, match="AWS_SECRET_ACCESS_KEY"):
        config.get_settings()


def test_partial_constructor_credentials_rejected():
    with pytest.raises(ValueError, match="both AWS credentials"):
        S3Storage(aws_access_key="incomplete")


async def test_presign_error_does_not_log_credentials(caplog):
    with patch("boto3.client") as client:
        storage = S3Storage()
        error = {"Error": {"Code": "AccessDenied", "Message": "https://example.org/?signature=private-marker"}}
        client.return_value.generate_presigned_url.side_effect = ClientError(error, "GetObject")
        assert await storage.get_download_url("test-files", "test-object") == ""
    assert "ClientError" in caplog.text
    assert "private-marker" not in caplog.text
