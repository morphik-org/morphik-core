from contextlib import nullcontext
from unittest.mock import Mock

import pytest

from core.vector_store.multi_vector_store import MultiVectorStore

pytestmark = pytest.mark.unit


async def test_delete_passes_document_id_as_a_parameter():
    conn = Mock()
    store = MultiVectorStore.__new__(MultiVectorStore)
    store.enable_external_storage = False
    store.storage = None
    store.get_connection = lambda: nullcontext(conn)

    assert await store.delete_chunks_by_document_id("report's copy")

    query, params = conn.execute.call_args.args
    assert query == "DELETE FROM multi_vector_embeddings WHERE document_id = %s"
    assert params == ("report's copy",)
