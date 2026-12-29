"""Check the API contract without starting workers or loading model weights."""

import sys
from types import SimpleNamespace
from unittest.mock import patch


def test_retrieval_routes_and_storage(monkeypatch):
    monkeypatch.setenv("POSTGRES_URI", "postgresql+asyncpg://localhost/test")
    services = SimpleNamespace(document_service=None, ingestion_service=None, v2_document_service=None)
    with patch.dict(sys.modules, {"core.services_init": services}):
        from core.api import app
        from core.database.models import Base

        paths = app.openapi()["paths"]
        assert "post" in paths["/retrieve/chunks"]
        assert "post" in paths["/ingest/file"]
        assert not {"/chat/{chat_id}", "/chats", "/chats/{chat_id}/title"}.intersection(paths)
        assert "chat_conversations" not in Base.metadata.tables
