"""
Morphik Python SDK for document ingestion and retrieval.
"""

from .async_ import AsyncMorphik
from .models import Document, MigrationDocumentResult, MigrationResult, Summary
from .sync import Morphik

__all__ = [
    "Morphik",
    "AsyncMorphik",
    "Document",
    "Summary",
    "MigrationDocumentResult",
    "MigrationResult",
]

__version__ = "2.0.0"
