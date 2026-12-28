from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator


def _reconstruct_metadata_types(metadata: Dict[str, Any], metadata_types: Dict[str, str]) -> Dict[str, Any]:
    """Reconstruct typed Python objects from stored string representations.

    Uses the metadata_types hints to convert ISO 8601 strings back to datetime/date objects,
    and decimal strings back to Decimal objects.

    Args:
        metadata: The metadata dictionary with string values
        metadata_types: Type hints for each field (e.g., {"created_at": "datetime"})

    Returns:
        Metadata dictionary with reconstructed typed values
    """
    if not metadata or not metadata_types:
        return metadata

    result = {}
    for key, value in metadata.items():
        type_hint = metadata_types.get(key)
        if value is None:
            result[key] = None
        elif type_hint == "datetime" and isinstance(value, str):
            try:
                result[key] = datetime.fromisoformat(value)
            except ValueError:
                result[key] = value  # Keep as string if parsing fails
        elif type_hint == "date" and isinstance(value, str):
            try:
                result[key] = date.fromisoformat(value)
            except ValueError:
                result[key] = value
        elif type_hint == "decimal" and isinstance(value, str):
            try:
                result[key] = Decimal(value)
            except Exception:
                result[key] = value
        else:
            result[key] = value
    return result


class Document(BaseModel):
    """Document metadata model"""

    external_id: str = Field(..., description="Unique document identifier")
    content_type: str = Field(..., description="Content type of the document")
    filename: Optional[str] = Field(None, description="Original filename if available")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="User-defined metadata")
    metadata_types: Dict[str, str] = Field(default_factory=dict, description="Per-field metadata type hints")
    storage_info: Dict[str, str] = Field(default_factory=dict, description="Storage-related information")
    system_metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="System-managed metadata (status, progress, timestamps)",
    )
    additional_metadata: Dict[str, Any] = Field(default_factory=dict, description="Ingestion-generated metadata")
    chunk_ids: List[str] = Field(default_factory=list, description="IDs of document chunks")
    summary_storage_key: Optional[str] = Field(None, description="Pointer to the stored summary blob")
    summary_version: Optional[int] = Field(None, description="Version number of the stored summary")
    summary_bucket: Optional[str] = Field(None, description="Bucket or container that stores the summary")
    summary_updated_at: Optional[str] = Field(None, description="Timestamp when the summary was last updated")
    page_count: Optional[int] = Field(None, description="Number of pages derived during ingestion")
    folder_name: Optional[str] = Field(None, description="Folder scope for the document")
    folder_path: Optional[str] = Field(None, description="Canonical folder path for the document")
    end_user_id: Optional[str] = Field(None, description="End-user scope for the document")
    app_id: Optional[str] = Field(None, description="App identifier for the document")

    # Client reference for update methods
    _client = None
    # When this document snapshot was pulled from the server (UTC), set at construction.
    _fetched_at: Optional[datetime] = PrivateAttr(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def _reconstruct_types(self) -> "Document":
        """Reconstruct typed metadata values from stored string representations."""
        if self.metadata and self.metadata_types:
            reconstructed = _reconstruct_metadata_types(self.metadata, self.metadata_types)
            object.__setattr__(self, "metadata", reconstructed)
        return self

    @property
    def status(self) -> Dict[str, Any]:
        """Processing status of the document **as of when it was fetched** (a snapshot).

        This reads the status already carried on the document (in ``system_metadata``) and
        does **not** make a network call. The returned dict includes:

        - ``status``: ``processing`` / ``completed`` / ``failed`` (or ``unknown``)
        - ``error``: error message when ``status == "failed"``
        - ``created_at`` / ``updated_at``: server timestamps for the document
        - ``as_of``: ISO-8601 timestamp of when this snapshot was pulled from the server
        - ``source``: ``"local"`` (read from the document) or ``"not_loaded"``

        If the document was fetched with a field projection that excluded the status
        (e.g. ``list_documents(fields=["metadata"])`` without ``"status"``), there is no
        local status and this returns ``status="unknown"`` / ``source="not_loaded"`` —
        **it does not make a network call.** To include status cheaply in a projection,
        add ``"status"`` to ``fields``; for the *current* live status, call :meth:`refresh`
        or :meth:`wait_for_completion` instead of re-reading this property in a loop.
        """
        sm = self.system_metadata or {}
        if "status" in sm:
            return {
                "document_id": self.external_id,
                "status": sm.get("status"),
                "error": sm.get("error"),
                "created_at": sm.get("created_at"),
                "updated_at": sm.get("updated_at"),
                "as_of": self._fetched_at.isoformat() if self._fetched_at else sm.get("updated_at"),
                "source": "local",
            }
        # Status was not fetched with this document (e.g. projected away). Do not silently
        # make a per-document API call — report it as not loaded.
        return {
            "document_id": self.external_id,
            "status": "unknown",
            "error": None,
            "as_of": self._fetched_at.isoformat() if self._fetched_at else None,
            "source": "not_loaded",
        }

    @property
    def is_processing(self) -> bool:
        """True if the document was still processing **as of when it was fetched** (snapshot).

        See :attr:`status`. Returns ``False`` if status was not loaded (projected away). Use
        :meth:`refresh` / :meth:`wait_for_completion` for the current state.
        """
        return self.status.get("status") == "processing"

    @property
    def is_ingested(self) -> bool:
        """True if the document had completed processing **as of when it was fetched** (snapshot).

        See :attr:`status`. Returns ``False`` if status was not loaded (projected away). Use
        :meth:`refresh` / :meth:`wait_for_completion` for the current state.
        """
        return self.status.get("status") == "completed"

    @property
    def is_failed(self) -> bool:
        """True if document processing had failed **as of when it was fetched** (snapshot).

        See :attr:`status`. Returns ``False`` if status was not loaded (projected away). Use
        :meth:`refresh` for the current state.
        """
        return self.status.get("status") == "failed"

    @property
    def error(self) -> Optional[str]:
        """Error message if processing had failed (snapshot; see :attr:`status`)."""
        status_info = self.status
        return status_info.get("error") if status_info.get("status") == "failed" else None

    def refresh(self) -> "Document":
        """Re-fetch this document from the server and return the updated snapshot.

        Use this (or :meth:`wait_for_completion`) when you need the *current* status rather
        than the snapshot carried on this object::

            doc = doc.refresh()
            if doc.is_ingested:
                ...

        Requires a document returned from a Morphik client method.
        """
        if self._client is None:
            raise ValueError(
                "Document instance not connected to a client. Use a document returned from a Morphik client method."
            )
        return self._client.get_document(self.external_id)

    def wait_for_completion(self, timeout_seconds=300, check_interval_seconds=2, progress_callback=None):
        """Wait for document processing to complete.

        Args:
            timeout_seconds: Maximum time to wait for completion (default: 300 seconds)
            check_interval_seconds: Time between status checks (default: 2 seconds)
            progress_callback: Optional callback function that receives progress updates.
                               Called with (current_step, total_steps, step_name, percentage)

        Returns:
            Document: Updated document with the latest status

        Raises:
            TimeoutError: If processing doesn't complete within the timeout period
            ValueError: If processing fails with an error
        """
        if self._client is None:
            raise ValueError(
                "Document instance not connected to a client. Use a document returned from a Morphik client method."
            )
        return self._client.wait_for_document_completion(
            self.external_id, timeout_seconds, check_interval_seconds, progress_callback
        )

    def update_with_text(
        self,
        content: str,
        filename: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        use_colpali: Optional[bool] = None,
    ) -> "Document":
        """
        Update this document by replacing its text content.

        Args:
            content: The new content (replaces existing)
            filename: Optional new filename for the document
            metadata: Additional metadata to merge (optional)
            use_colpali: Whether to use multi-vector embedding

        Returns:
            Document: Updated document metadata
        """
        if self._client is None:
            raise ValueError(
                "Document instance not connected to a client. Use a document returned from a Morphik client method."
            )

        return self._client.update_document_with_text(
            document_id=self.external_id,
            content=content,
            filename=filename,
            metadata=metadata,
            use_colpali=use_colpali,
        )

    def update_with_file(
        self,
        file: "Union[str, bytes, BinaryIO, Path]",
        filename: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        use_colpali: Optional[bool] = None,
    ) -> "Document":
        """
        Update this document by replacing its content with a new file.

        Args:
            file: File to use (path string, bytes, file object, or Path)
            filename: Name of the file
            metadata: Additional metadata to merge (optional)
            use_colpali: Whether to use multi-vector embedding

        Returns:
            Document: Updated document metadata
        """
        if self._client is None:
            raise ValueError(
                "Document instance not connected to a client. Use a document returned from a Morphik client method."
            )

        return self._client.update_document_with_file(
            document_id=self.external_id,
            file=file,
            filename=filename,
            metadata=metadata,
            use_colpali=use_colpali,
        )

    def update_metadata(
        self,
        metadata: Dict[str, Any],
    ) -> "Document":
        """
        Update this document's metadata only.

        Args:
            metadata: Metadata to update

        Returns:
            Document: Updated document metadata
        """
        if self._client is None:
            raise ValueError(
                "Document instance not connected to a client. Use a document returned from a Morphik client method."
            )

        return self._client.update_document_metadata(document_id=self.external_id, metadata=metadata)

    def get_summary(self) -> "Summary":
        """
        Retrieve the latest summary for this document.

        Returns:
            Summary: The document's summary content and metadata
        """
        if self._client is None:
            raise ValueError(
                "Document instance not connected to a client. Use a document returned from a Morphik client method."
            )
        return self._client.get_document_summary(document_id=self.external_id)

    def upsert_summary(
        self,
        content: str,
        *,
        versioning: bool = True,
        overwrite_latest: bool = False,
    ) -> "Summary":
        """
        Create or update a summary for this document.

        Args:
            content: Summary content (markdown/text)
            versioning: When True, increments version instead of overwriting
            overwrite_latest: Allow overwriting when versioning is disabled

        Returns:
            Summary: The created/updated summary
        """
        if self._client is None:
            raise ValueError(
                "Document instance not connected to a client. Use a document returned from a Morphik client method."
            )
        return self._client.upsert_document_summary(
            document_id=self.external_id,
            content=content,
            versioning=versioning,
            overwrite_latest=overwrite_latest,
        )


class Summary(BaseModel):
    """Summary payload for documents and folders."""

    content: str = Field(..., description="Summary content (markdown/text)")
    storage_key: str = Field(..., description="Pointer to the stored summary blob")
    bucket: Optional[str] = Field(None, description="Bucket or container that stores the summary")
    version: int = Field(..., description="Version number of the stored summary")
    updated_at: Optional[str] = Field(None, description="Timestamp when the summary was last updated")


class IngestionOptions(BaseModel):
    """Normalized options controlling post-analysis ingestion."""

    ingest: bool = Field(default=False, description="Whether to enqueue ingestion after metadata extraction.")
    use_colpali: bool = Field(
        default=False,
        description="Whether to use Morphik's ColPali-style embeddings during ingestion (recommended for quality).",
    )
    folder_name: Optional[str] = Field(
        default=None,
        description="Optional target folder path for the ingested document. Only a single folder is supported.",
    )
    end_user_id: Optional[str] = Field(default=None, description="Optional end-user scope for the operation.")
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Metadata to merge into the ingested document when ingestion is triggered.",
    )

    model_config = ConfigDict(extra="forbid")


class DocumentQueryResponse(BaseModel):
    """Response model for Morphik On-the-Fly document queries with optional ingestion follow-up."""

    structured_output: Optional[Any] = Field(
        default=None,
        description="Structured output returned by Morphik On-the-Fly when a schema is provided.",
    )
    extracted_metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Structured output coerced to metadata when possible.",
    )
    text_output: Optional[str] = Field(
        default=None,
        description="Unstructured text output when no schema is enforced.",
    )
    ingestion_enqueued: bool = Field(
        default=False,
        description="True when the document was queued for ingestion after extraction.",
    )
    ingestion_document: Optional[Document] = Field(
        default=None,
        description="Queued document stub when ingestion_enqueued is true.",
    )
    input_metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Original metadata supplied alongside the request.",
    )
    combined_metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Metadata that would be used if ingestion is performed (original metadata merged with extracted fields when available).",
    )
    ingestion_options: IngestionOptions = Field(
        default_factory=IngestionOptions,
        description="Normalized ingestion options applied to this request.",
    )

    model_config = ConfigDict(extra="ignore")


class ChunkResult(BaseModel):
    """Query result at chunk level"""

    content: str = Field(..., description="Chunk content")
    score: float = Field(..., description="Relevance score")
    document_id: str = Field(..., description="Parent document ID")
    chunk_number: int = Field(..., description="Chunk sequence number")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Document metadata")
    content_type: str = Field(..., description="Content type")
    filename: Optional[str] = Field(None, description="Original filename")
    download_url: Optional[str] = Field(None, description="URL to download full document")


class DocumentContent(BaseModel):
    """Represents either a URL or content string"""

    type: Literal["url", "string"] = Field(..., description="Content type (url or string)")
    value: str = Field(..., description="The actual content or URL")
    filename: Optional[str] = Field(None, description="Filename when type is url")

    @field_validator("filename")
    def filename_only_for_url(cls, v, values):
        if values.data.get("type") == "url" and v is None:
            raise ValueError("filename is required when type is url")
        return v


class DocumentResult(BaseModel):
    """Query result at document level"""

    score: float = Field(..., description="Relevance score")
    document_id: str = Field(..., description="Document ID")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Document metadata")
    content: DocumentContent = Field(..., description="Document content or URL")


class ChunkSource(BaseModel):
    """Source information for a chunk used in completion"""

    document_id: str = Field(..., description="ID of the source document")
    chunk_number: int = Field(..., description="Chunk number within the document")
    score: Optional[float] = Field(None, description="Relevance score")


class FolderCount(BaseModel):
    """Document count for a folder"""

    folder: Optional[str] = Field(None, description="Folder name (None for root)")
    count: int = Field(..., description="Number of documents in folder")


class ListDocsResponse(BaseModel):
    """Response model for list_documents with pagination and aggregates"""

    documents: List[Document] = Field(default_factory=list, description="List of documents")
    skip: int = Field(..., description="Pagination offset used")
    limit: int = Field(..., description="Limit used")
    returned_count: int = Field(..., description="Number of documents in this response")
    total_count: Optional[int] = Field(None, description="Total matching documents (if include_total_count=True)")
    has_more: bool = Field(False, description="Whether more documents exist beyond this page")
    next_skip: Optional[int] = Field(None, description="Skip value for next page")
    status_counts: Optional[Dict[str, int]] = Field(None, description="Document counts by status")
    folder_counts: Optional[List[FolderCount]] = Field(None, description="Document counts by folder")


class MigrationDocumentResult(BaseModel):
    """Per-document result from a migration run."""

    source_document_id: str = Field(..., description="Document ID in the source Morphik app")
    target_document_id: Optional[str] = Field(None, description="Document ID in the target Morphik app")
    filename: Optional[str] = Field(None, description="Migrated filename")
    status: Literal["created", "skipped", "failed"] = Field(..., description="Migration outcome")
    error: Optional[str] = Field(None, description="Error message when status is failed")


class MigrationResult(BaseModel):
    """Summary returned by client.migrate."""

    documents: List[MigrationDocumentResult] = Field(default_factory=list)
    total_source_count: Optional[int] = Field(None, description="Total matching source documents, when available")
    attempted_count: int = Field(..., description="Number of source documents attempted")
    created_count: int = Field(..., description="Number of target documents created")
    skipped_count: int = Field(..., description="Number of target documents skipped because they already existed")
    failed_count: int = Field(..., description="Number of documents that failed migration")


class IngestTextRequest(BaseModel):
    """Request model for ingesting text content"""

    model_config = ConfigDict(extra="allow")

    content: str
    filename: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    metadata_types: Optional[Dict[str, str]] = Field(default=None)
    use_colpali: bool = Field(default=False)


class FolderInfo(BaseModel):
    """Folder metadata model"""

    id: str = Field(..., description="Unique folder identifier")
    name: str = Field(..., description="Folder name")
    full_path: Optional[str] = Field(None, description="Canonical folder path from the root")
    parent_id: Optional[str] = Field(None, description="Parent folder identifier")
    depth: Optional[int] = Field(None, description="Depth of the folder in the hierarchy (root = 1)")
    child_count: Optional[int] = Field(None, description="Number of direct child folders")
    description: Optional[str] = Field(None, description="Folder description")
    document_ids: Optional[List[str]] = Field(default_factory=list, description="IDs of documents in the folder")
    system_metadata: Dict[str, Any] = Field(default_factory=dict, description="System-managed metadata")
    app_id: Optional[str] = Field(None, description="Application ID associated with the folder")
    end_user_id: Optional[str] = Field(None, description="End user ID associated with the folder")
    summary_storage_key: Optional[str] = Field(None, description="Pointer to the stored summary blob")
    summary_version: Optional[int] = Field(None, description="Version number of the stored summary")
    summary_bucket: Optional[str] = Field(None, description="Bucket or container for the stored summary")
    summary_updated_at: Optional[str] = Field(None, description="Timestamp when the summary was last updated")


class DocumentPagesResponse(BaseModel):
    """Response for document pages extraction endpoint"""

    document_id: str = Field(..., description="ID of the document")
    pages: List[str] = Field(..., description="List of page contents as base64 strings or URLs")
    start_page: int = Field(..., description="Start page number (1-indexed)")
    end_page: int = Field(..., description="End page number (1-indexed)")
    total_pages: int = Field(..., description="Total number of pages in the document")


class ChunkGroup(BaseModel):
    """Represents a group of chunks: one main match + its padding chunks"""

    main_chunk: ChunkResult = Field(..., description="The primary matched chunk")
    padding_chunks: List[ChunkResult] = Field(default_factory=list, description="Surrounding context chunks")
    total_chunks: int = Field(..., description="Total number of chunks in this group")


class GroupedChunkResponse(BaseModel):
    """Response that includes both flat results and grouped results for UI"""

    chunks: List[ChunkResult] = Field(..., description="Flat list of all chunks (for backward compatibility)")
    groups: List[ChunkGroup] = Field(..., description="Grouped chunks for UI display")
    total_results: int = Field(..., description="Total number of unique chunks")
    has_padding: bool = Field(..., description="Whether padding was applied to any results")


class FolderSummary(BaseModel):
    """Summary information for a folder"""

    id: str = Field(..., description="Unique folder identifier")
    name: str = Field(..., description="Folder name")
    full_path: Optional[str] = Field(None, description="Canonical folder path from the root")
    parent_id: Optional[str] = Field(None, description="Parent folder identifier")
    depth: Optional[int] = Field(None, description="Depth of the folder in the hierarchy (root = 1)")
    description: Optional[str] = Field(None, description="Folder description")
    doc_count: int = Field(default=0, description="Number of documents in folder")
    updated_at: Optional[str] = Field(None, description="Last update timestamp")


class FolderDocumentInfo(BaseModel):
    """Document count and status information for a folder"""

    total_count: Optional[int] = Field(None, description="Total document count")
    status_counts: Optional[Dict[str, int]] = Field(None, description="Document counts by status")
    documents: Optional[List[Document]] = Field(None, description="Paginated list of documents")


class FolderDetails(BaseModel):
    """Folder details with optional document summary"""

    folder: FolderInfo = Field(..., description="Folder information")
    document_info: Optional[FolderDocumentInfo] = Field(None, description="Document statistics and list")


class FolderDetailsResponse(BaseModel):
    """Response wrapping folder detail entries"""

    folders: List[FolderDetails] = Field(..., description="List of folder details")


class AppStorageUsageResponse(BaseModel):
    """Storage usage metrics for the authenticated app"""

    app_id: str = Field(..., description="Application ID")
    doc_raw_bytes_mb: float = Field(..., description="Raw document storage size in MB")
    chunk_raw_bytes_mb: float = Field(..., description="Chunk storage size in MB")
    multivector_mb: float = Field(..., description="Multivector storage size in MB")
    total_mb: float = Field(..., description="Total storage size in MB")
    document_count: int = Field(..., description="Total number of documents for the app")


class ServiceStatus(BaseModel):
    """Status of an individual service"""

    name: str = Field(..., description="Service name")
    status: str = Field(..., description="Health status for the service")
    message: Optional[str] = Field(None, description="Optional detail message")
    response_time_ms: Optional[float] = Field(None, description="Service response time in ms")


class DetailedHealthCheckResponse(BaseModel):
    """Response payload for detailed health checks."""

    status: str = Field(..., description="Overall health status")
    services: List[ServiceStatus] = Field(..., description="Per-service status details")
    timestamp: str = Field(..., description="Timestamp for the health check")


class LogResponse(BaseModel):
    """Public serialisable view of a telemetry event."""

    timestamp: str = Field(..., description="Event timestamp")
    user_id: str = Field(..., description="User identifier")
    operation_type: str = Field(..., description="Operation type")
    status: str = Field(..., description="Operation status")
    tokens_used: int = Field(..., description="Tokens consumed")
    duration_ms: float = Field(..., description="Operation duration in milliseconds")
    app_id: Optional[str] = Field(None, description="Application ID")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Optional metadata payload")
    error: Optional[str] = Field(None, description="Optional error message")


class RequeueIngestionJob(BaseModel):
    """Job descriptor for requeueing ingestion tasks."""

    external_id: str = Field(..., description="External document identifier")
    use_colpali: Optional[bool] = Field(
        None,
        description="Override ColPali usage for this document (True/False).",
    )


class RequeueIngestionResult(BaseModel):
    """Result information for a requeued ingestion job."""

    external_id: str = Field(..., description="External document identifier")
    status: str = Field(..., description="Outcome status for this job")
    message: Optional[str] = Field(None, description="Optional human-readable message")


class RequeueIngestionResponse(BaseModel):
    """Response payload for requeueing ingestion jobs."""

    results: List[RequeueIngestionResult] = Field(..., description="Per-document outcomes")
