"""Keep the retrieval API consistent across sync, async and scoped clients."""

import pytest
from morphik.async_ import AsyncFolder, AsyncMorphik, AsyncUserScope
from morphik.sync import Folder, Morphik, UserScope


@pytest.mark.parametrize("client", [Morphik, AsyncMorphik, Folder, AsyncFolder, UserScope, AsyncUserScope])
def test_retrieval_surface(client):
    assert not hasattr(client, "query")
    assert callable(client.retrieve_chunks)
    assert callable(client.retrieve_docs)
    assert not hasattr(client, "query_document")
    assert not hasattr(client, "get_chat_history")
    assert not hasattr(client, "list_chat_conversations")
