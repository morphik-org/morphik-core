import asyncio
import json
import logging
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np
import psycopg
import torch
from pgvector.psycopg import Bit, register_vector
from psycopg_pool import ConnectionPool

from core.config import get_settings
from core.models.chunk import DocumentChunk
from core.storage.base_storage import BaseStorage
from core.storage.local_storage import LocalStorage
from core.storage.s3_storage import S3Storage
from core.storage.utils_file_extensions import detect_file_type
from core.utils.fast_ops import binary_quantize, binary_quantize_packed, bytes_to_data_uri, encode_base64

from .base_vector_store import BaseVectorStore
from .utils import (
    MULTIVECTOR_CHUNKS_BUCKET,
    build_store_metrics,
    derive_repaired_image_key,
    is_storage_key,
    normalize_storage_key,
    reset_pooled_connection,
    storage_provider_name,
)

logger = logging.getLogger(__name__)

# Constants for external storage
DEFAULT_APP_ID = "default"  # Fallback for local usage when app_id is None


class MultiVectorStore(BaseVectorStore):
    """PostgreSQL implementation for storing and querying multi-vector embeddings using psycopg."""

    def __init__(
        self,
        uri: str,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        auto_initialize: bool = True,
        enable_external_storage: bool = True,
    ):
        """Initialize PostgreSQL connection for multi-vector storage.

        Args:
            uri: PostgreSQL connection URI
            max_retries: Maximum number of connection retry attempts
            retry_delay: Delay in seconds between retry attempts
            auto_initialize: Whether to automatically initialize the store
            enable_external_storage: Whether to use external storage for chunks
        """
        # Convert SQLAlchemy URI to psycopg format if needed
        if uri.startswith("postgresql+asyncpg://"):
            uri = uri.replace("postgresql+asyncpg://", "postgresql://")
        self.uri = uri
        # Shared connection pool – re-uses sockets across jobs, avoids TLS
        # handshakes and auth for every INSERT call.  A small pool is enough
        # because inserts are short-lived.
        self.pool: ConnectionPool = ConnectionPool(conninfo=self.uri, min_size=1, max_size=10, timeout=60)
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        # Initialize external storage if enabled
        self.enable_external_storage = enable_external_storage
        self.storage: Optional[BaseStorage] = None
        self._document_app_id_cache: Dict[str, str] = {}  # Cache for document app_ids

        if enable_external_storage:
            self.storage = self._init_storage()
            try:
                conc = max(1, int(get_settings().S3_UPLOAD_CONCURRENCY))
            except Exception:
                conc = 16
            self._content_upload_sem = asyncio.Semaphore(conc)
        else:
            self._content_upload_sem = None
        self._last_store_metrics: Dict[str, Any] = {}

        # Optionally initialize database objects (tables, functions, etc.)
        # This ensures that required items like the max_sim function exist and
        # avoids runtime errors when the store is first used.
        if auto_initialize:
            try:
                self.initialize()
            except Exception as exc:
                # Log the failure but do not crash the application – callers
                # can still attempt explicit initialization or handle errors.
                logger.error("Auto-initialization of MultiVectorStore failed: %s", exc)

    @staticmethod
    def _parse_metadata(meta: Optional[str]) -> Dict[str, Any]:
        """Robustly parse metadata stored as JSON or Python dict string.

        Some historical rows stored `str(dict)` rather than JSON; handle both.
        """
        if not meta:
            return {}
        try:
            return json.loads(meta)
        except Exception:
            pass
        try:
            import ast

            obj = ast.literal_eval(meta)
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}

    def _init_storage(self) -> BaseStorage:
        """Initialize appropriate storage backend based on settings."""
        try:
            settings = get_settings()
            if settings.STORAGE_PROVIDER == "aws-s3":
                logger.info("Initializing S3 storage for multi-vector chunks")
                return S3Storage(
                    aws_access_key=settings.AWS_ACCESS_KEY,
                    aws_secret_key=settings.AWS_SECRET_ACCESS_KEY,
                    region_name=settings.AWS_REGION,
                    default_bucket=MULTIVECTOR_CHUNKS_BUCKET,
                    upload_concurrency=settings.S3_UPLOAD_CONCURRENCY,
                )
            else:
                logger.info("Initializing local storage for multi-vector chunks")
                storage_path = getattr(settings, "LOCAL_STORAGE_PATH", "./storage")
                return LocalStorage(storage_path=storage_path)
        except Exception as e:
            logger.error(f"Failed to initialize external storage: {e}")
            return None

    @contextmanager
    def get_connection(self):
        """Get a PostgreSQL connection with retry logic.

        Yields:
            A PostgreSQL connection object

        Raises:
            psycopg.OperationalError: If all connection attempts fail
        """
        attempt = 0
        last_error = None

        # Try to establish a new connection with retries
        while attempt < self.max_retries:
            try:
                # Borrow a pooled connection (blocking wait). Autocommit stays
                # disabled so we can batch-commit.
                conn = self.pool.getconn()

                try:
                    yield conn
                    return
                finally:
                    # Release connection back to the pool
                    try:
                        if reset_pooled_connection(conn, logger):
                            self.pool.putconn(conn)
                        else:
                            conn.close()
                    except Exception:
                        try:
                            conn.close()
                        except Exception:
                            pass
            except psycopg.OperationalError as e:
                last_error = e
                attempt += 1
                if attempt < self.max_retries:
                    logger.warning(
                        f"Connection attempt {attempt} failed: {str(e)}. Retrying in {self.retry_delay} seconds..."
                    )
                    time.sleep(self.retry_delay)

        # If we get here, all retries failed
        logger.error(f"All connection attempts failed after {self.max_retries} retries: {str(last_error)}")
        raise last_error

    def initialize(self):
        """Initialize database tables and max_sim function."""
        try:
            # Use the connection with retry logic
            with self.get_connection() as conn:
                # Register vector extension
                conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
                register_vector(conn)

            # First check if the table exists and if it has the required columns
            with self.get_connection() as conn:
                check_table = conn.execute(
                    """
                    SELECT EXISTS (
                        SELECT FROM information_schema.tables
                        WHERE table_name = 'multi_vector_embeddings'
                    );
                """
                ).fetchone()[0]

                if check_table:
                    # Check if document_id column exists
                    has_document_id = conn.execute(
                        """
                        SELECT EXISTS (
                            SELECT FROM information_schema.columns
                            WHERE table_name = 'multi_vector_embeddings' AND column_name = 'document_id'
                        );
                    """
                    ).fetchone()[0]

                    # If the table exists but doesn't have document_id, we need to add the required columns
                    if not has_document_id:
                        logger.info("Updating multi_vector_embeddings table with required columns")
                        conn.execute(
                            """
                            ALTER TABLE multi_vector_embeddings
                            ADD COLUMN document_id TEXT,
                            ADD COLUMN chunk_number INTEGER,
                            ADD COLUMN content TEXT,
                            ADD COLUMN chunk_metadata TEXT
                        """
                        )
                        conn.execute(
                            """
                            ALTER TABLE multi_vector_embeddings
                            ALTER COLUMN document_id SET NOT NULL
                        """
                        )

                        # Add a commit to ensure changes are applied
                        conn.commit()
                else:
                    # Create table if it doesn't exist with all required columns
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS multi_vector_embeddings (
                            id BIGSERIAL PRIMARY KEY,
                            document_id TEXT NOT NULL,
                            chunk_number INTEGER NOT NULL,
                            content TEXT NOT NULL,
                            chunk_metadata TEXT,
                            embeddings BIT(128)[]
                        )
                    """
                    )

                # Add a commit to ensure table creation is complete
                conn.commit()

            try:
                # Create index on document_id
                with self.get_connection() as conn:
                    conn.execute(
                        """
                        CREATE INDEX IF NOT EXISTS idx_multi_vector_document_id
                        ON multi_vector_embeddings (document_id)
                    """
                    )
            except Exception as e:
                # Log index creation failure but continue
                logger.warning(f"Failed to create index: {str(e)}")

            # Create max_sim function for multi-vector similarity search
            # This function is specific to multi-vector operations and belongs here
            try:
                with self.get_connection() as conn:
                    exists_check = conn.execute(
                        """
                        SELECT EXISTS (
                            SELECT 1 FROM pg_proc
                            WHERE proname = 'max_sim'
                            AND pg_get_function_arguments(oid) = 'document bit[], query bit[]'
                        )
                    """
                    ).fetchone()[0]

                    if not exists_check:
                        logger.info("Creating max_sim function for multi-vector similarity search")
                        conn.execute(
                            """
                            CREATE OR REPLACE FUNCTION public.max_sim(document bit[], query bit[])
                            RETURNS double precision
                            LANGUAGE SQL
                            IMMUTABLE
                            PARALLEL SAFE
                            AS $$
                                WITH queries AS (
                                    SELECT row_number() OVER () AS query_number, *
                                    FROM (SELECT unnest(query) AS query) AS foo
                                ),
                                documents AS (
                                    SELECT unnest(document) AS document
                                ),
                                similarities AS (
                                    SELECT
                                        query_number,
                                        1.0 - (bit_count(document # query)::float /
                                            greatest(bit_length(query), 1)::float) AS similarity
                                    FROM queries CROSS JOIN documents
                                ),
                                max_similarities AS (
                                    SELECT MAX(similarity) AS max_similarity FROM similarities GROUP BY query_number
                                )
                                SELECT COALESCE(SUM(max_similarity), 0.0) FROM max_similarities
                            $$
                        """
                        )
                        conn.commit()
                        logger.info("Created max_sim function successfully")
                    else:
                        logger.debug("max_sim function already exists")

            except Exception as e:
                logger.error(f"Error creating or checking max_sim function: {str(e)}")
                # Continue - we'll get a runtime error if the function is actually missing

            logger.info("MultiVectorStore initialized successfully")
            return True
        except Exception as e:
            logger.error(f"Error initializing MultiVectorStore: {str(e)}")
            return False

    def _binary_quantize(self, embeddings: Union[np.ndarray, torch.Tensor, List]) -> List[Bit]:
        """Convert embeddings to binary format for PostgreSQL BIT[] arrays.

        Uses Rust-optimized binary quantization when available (5-10x faster).
        """
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.cpu().numpy()
        if isinstance(embeddings, list) and not isinstance(embeddings[0], np.ndarray):
            embeddings = np.array(embeddings)

        # Bit(bytes) infers the bit length as 8 * len(bytes), so the packed path
        # is only valid when the dimension is byte-aligned (always true for ColPali's 128).
        if np.shape(embeddings)[-1] % 8 == 0:
            return [Bit(packed) for packed in binary_quantize_packed(embeddings)]

        binary_lists = binary_quantize(embeddings)
        return [Bit(bits) for bits in binary_lists]

    async def _get_document_app_id(self, document_id: str) -> str:
        """Get app_id for a document, with caching."""
        if document_id in self._document_app_id_cache:
            return self._document_app_id_cache[document_id]

        try:
            query = "SELECT app_id FROM documents WHERE external_id = %s"
            with self.get_connection() as conn:
                result = conn.execute(query, (document_id,)).fetchone()

            app_id = result[0] if result and result[0] else DEFAULT_APP_ID
            self._document_app_id_cache[document_id] = app_id
            return app_id
        except Exception as e:
            logger.warning(f"Failed to get app_id for document {document_id}: {e}")
            return DEFAULT_APP_ID

    def _determine_file_extension(self, content: str, chunk_metadata: Optional[str]) -> str:
        """Determine appropriate file extension based on content and metadata.

        Handles both raw base64 strings and data URIs (e.g. "data:image/png;base64,...").
        """
        try:
            if chunk_metadata:
                metadata = json.loads(chunk_metadata)
                is_image = metadata.get("is_image", False)
                if is_image:
                    # Prefer the data URI's MIME when present; otherwise sniff content
                    if isinstance(content, str) and content.startswith("data:"):
                        try:
                            header = content.split(",", 1)[0]
                            mime = header.split(":", 1)[1].split(";", 1)[0]
                            mime_to_ext = {
                                "image/jpeg": ".jpg",
                                "image/jpg": ".jpg",
                                "image/png": ".png",
                                "image/webp": ".webp",
                                "image/gif": ".gif",
                                "image/bmp": ".bmp",
                                "image/tiff": ".tiff",
                            }
                            return mime_to_ext.get(mime, ".bin")
                        except Exception:
                            pass
                    return detect_file_type(content)
                else:
                    return ".txt"
            # No metadata, try to auto-detect
            return detect_file_type(content)
        except (json.JSONDecodeError, Exception) as e:
            logger.warning(f"Error parsing chunk metadata: {e}")
            return detect_file_type(content)

    def _generate_storage_key(self, app_id: str, document_id: str, chunk_number: int, extension: str) -> str:
        """Generate storage key path."""
        return f"{app_id}/{document_id}/{chunk_number}{extension}"

    async def _store_content_externally(
        self,
        content: str,
        document_id: str,
        chunk_number: int,
        chunk_metadata: Optional[str],
        app_id: Optional[str] = None,
    ) -> Tuple[Optional[str], int]:
        """Store chunk content in external storage and return (storage key, bytes stored)."""
        if not self.storage:
            return None, 0

        try:
            # Use provided app_id or fall back to document lookup
            if app_id is None:
                if document_id not in self._document_app_id_cache:
                    logger.warning(f"No app_id provided for document {document_id}, falling back to database lookup")
                app_id = await self._get_document_app_id(document_id)
            else:
                logger.debug(f"Using provided app_id: {app_id} for document {document_id}")

            # Determine file extension
            extension = self._determine_file_extension(content, chunk_metadata)

            # Generate storage key
            storage_key = self._generate_storage_key(app_id, document_id, chunk_number, extension)

            # Store content in external storage
            if extension == ".txt":
                # For text content, store as-is without base64 encoding
                # Convert content to base64 for storage interface compatibility
                content_bytes = content.encode("utf-8")
                content_b64 = encode_base64(content_bytes)
                await self.storage.upload_from_base64(
                    content=content_b64, key=storage_key, content_type="text/plain", bucket=MULTIVECTOR_CHUNKS_BUCKET
                )
            else:
                # For images, content should already be base64
                await self.storage.upload_from_base64(
                    content=content, key=storage_key, bucket=MULTIVECTOR_CHUNKS_BUCKET
                )

            logger.debug(f"Stored chunk content externally with key: {storage_key}")
            payload_bytes = 0
            try:
                payload_bytes = await self.storage.get_object_size(MULTIVECTOR_CHUNKS_BUCKET, storage_key)
            except Exception as size_err:  # noqa: BLE001
                logger.warning("Failed reading stored size for chunk %s: %s", storage_key, size_err)
            return storage_key, payload_bytes

        except Exception as e:
            logger.error(f"Failed to store content externally for {document_id}-{chunk_number}: {e}")
            return None, 0

    def _is_storage_key(self, content: str) -> bool:
        """Check if content field contains a storage key rather than actual content."""
        # Storage keys are short paths with slashes, not base64/long content
        return is_storage_key(content)

    def _collect_storage_keys(self, document_id: str) -> Set[str]:
        """Gather storage keys for a document before deletion."""
        keys: Set[str] = set()
        rows: List[Tuple[str]] = []
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT content
                        FROM multi_vector_embeddings
                        WHERE document_id = %s
                        """,
                        (document_id,),
                    )
                    rows = cur.fetchall()
            for (content,) in rows:
                if isinstance(content, str) and self._is_storage_key(content):
                    keys.add(normalize_storage_key(content))
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to collect external storage keys for document %s: %s",
                document_id,
                exc,
            )
        return keys

    async def _delete_external_storage_objects(self, keys: Set[str], document_id: str) -> None:
        """Remove external storage objects associated with a document."""
        if not self.storage:
            return

        key_list = [key for key in keys if key]
        delete_tasks = [self.storage.delete_file(MULTIVECTOR_CHUNKS_BUCKET, key) for key in key_list]
        if not delete_tasks:
            return

        results = await asyncio.gather(*delete_tasks, return_exceptions=True)
        for key, result in zip(key_list, results):
            if isinstance(result, Exception):
                logger.warning(
                    "Failed to delete external storage key %s for document %s: %s",
                    key,
                    document_id,
                    result,
                )

    async def _retrieve_content_from_storage(self, storage_key: str, chunk_metadata: Optional[str]) -> str:
        """Retrieve content from external storage and convert to expected format."""
        logger.debug(f"Attempting to retrieve content from storage key: {storage_key}")

        if not self.storage:
            logger.warning(f"External storage not available for retrieving key: {storage_key}")
            return storage_key  # Return storage key as fallback

        try:
            metadata = self._parse_metadata(chunk_metadata) if chunk_metadata else {}
            is_image = metadata.get("is_image", False)
            mime = metadata.get("mime_type") if is_image else None

            # Download content from storage (support legacy keys with bucket prefix)
            logger.debug(f"Downloading from bucket: {MULTIVECTOR_CHUNKS_BUCKET}, key candidates for: {storage_key}")
            key_candidates = []
            repaired_key = derive_repaired_image_key(storage_key, is_image=is_image, mime_type=mime)
            if repaired_key:
                key_candidates.append(repaired_key)
            key_candidates.append(storage_key)
            # Legacy form where bucket name was prefixed into the key
            key_candidates.append(f"{MULTIVECTOR_CHUNKS_BUCKET}/{storage_key}")
            # Also consider .txt suffix variants (legacy text chunks)
            key_candidates.append(f"{storage_key}.txt")
            key_candidates.append(f"{MULTIVECTOR_CHUNKS_BUCKET}/{storage_key}.txt")
            # Replace extension with .txt and .txt.txt
            try:
                from pathlib import Path as _Path

                ext = _Path(storage_key).suffix
                without_ext = storage_key[: -len(ext)] if ext else storage_key
                key_candidates.append(f"{without_ext}.txt")
                key_candidates.append(f"{MULTIVECTOR_CHUNKS_BUCKET}/{without_ext}.txt")
                key_candidates.append(f"{without_ext}.txt.txt")
                key_candidates.append(f"{MULTIVECTOR_CHUNKS_BUCKET}/{without_ext}.txt.txt")
            except Exception:
                pass
            key_candidates = list(dict.fromkeys(key_candidates))

            content_bytes = None
            last_err = None
            for candidate in key_candidates:
                try:
                    content_bytes = await self.storage.download_file(bucket=MULTIVECTOR_CHUNKS_BUCKET, key=candidate)
                    if content_bytes:
                        storage_key = candidate
                        break
                except Exception as e:
                    last_err = e
                    continue
            if not content_bytes:
                if last_err:
                    raise last_err
                logger.error(f"No content downloaded for storage key: {storage_key}")
                return storage_key

            if not content_bytes:
                logger.error(f"No content downloaded for storage key: {storage_key}")
                return storage_key

            logger.debug(f"Downloaded {len(content_bytes)} bytes for key: {storage_key}")

            # Determine if this should be returned as base64 or text
            try:
                logger.debug(f"Chunk metadata indicates is_image: {is_image}")

                if is_image:
                    # For images, return a data URI string to preserve previous behavior.
                    # If the stored object is already a data URI string, return it unchanged.
                    try:
                        as_text = content_bytes.decode("utf-8")
                        if as_text.strip().startswith("data:") and "," in as_text:
                            return as_text
                    except Exception:
                        pass

                    # Otherwise, build a data URI from raw bytes using mime from metadata or by sniffing magic bytes.
                    mime = metadata.get("mime_type")
                    if not mime:
                        b = content_bytes
                        if b.startswith(b"\x89PNG\r\n\x1a\n"):
                            mime = "image/png"
                        elif b.startswith(b"\xff\xd8"):
                            mime = "image/jpeg"
                        elif b.startswith(b"GIF8"):
                            mime = "image/gif"
                        elif b.startswith(b"BM"):
                            mime = "image/bmp"
                        elif b.startswith(b"II*\x00") or b.startswith(b"MM\x00*"):
                            mime = "image/tiff"
                        elif b.startswith(b"RIFF") and b"WEBP" in b[:16]:
                            mime = "image/webp"
                        else:
                            mime = "image/png"
                    return bytes_to_data_uri(content_bytes, mime)

                # Not an image; treat as text if valid UTF-8
                try:
                    return content_bytes.decode("utf-8")
                except UnicodeDecodeError:
                    # Binary fallback → base64
                    return encode_base64(content_bytes)
            except Exception as e:
                logger.warning(f"Error determining content type for {storage_key}: {e}")
                try:
                    return content_bytes.decode("utf-8")
                except UnicodeDecodeError:
                    return encode_base64(content_bytes)

        except Exception as e:
            logger.error(f"Failed to retrieve content from storage key {storage_key}: {e}", exc_info=True)
            return storage_key  # Return storage key as fallback

    async def store_embeddings(
        self, chunks: List[DocumentChunk], app_id: Optional[str] = None
    ) -> Tuple[bool, List[str], Dict[str, Any]]:
        """Store document chunks with their multi-vector embeddings."""
        # Prepare a list of row tuples for executemany
        rows = []
        # Filter out chunks without embeddings to avoid wasted storage work
        valid_chunks: List[DocumentChunk] = []
        for chunk in chunks:
            if not hasattr(chunk, "embedding") or chunk.embedding is None:
                logger.error(f"Missing embeddings for chunk {chunk.document_id}-{chunk.chunk_number}")
                continue
            valid_chunks.append(chunk)

        if not valid_chunks:
            self._last_store_metrics = build_store_metrics(
                chunk_payload_backend=storage_provider_name(self.storage),
                multivector_backend="postgres",
                vector_store_backend="postgres",
            )
            return True, [], self._last_store_metrics

        resolved_app_id = app_id
        if resolved_app_id is None:
            doc_id = valid_chunks[0].document_id
            if all(chunk.document_id == doc_id for chunk in valid_chunks):
                resolved_app_id = await self._get_document_app_id(doc_id)

        # Parallelize external content storage when enabled
        storage_keys: List[Optional[str]] = [None] * len(valid_chunks)
        payload_sizes: List[int] = [0] * len(valid_chunks)
        if self.enable_external_storage and self.storage:
            payload_start = time.perf_counter()

            async def _store_content(idx: int, c: DocumentChunk) -> None:
                sem = getattr(self, "_content_upload_sem", None)
                if sem:
                    async with sem:
                        storage_key, payload_bytes = await self._store_content_externally(
                            c.content, c.document_id, c.chunk_number, json.dumps(c.metadata or {}), resolved_app_id
                        )
                        storage_keys[idx] = storage_key
                        if storage_key:
                            payload_sizes[idx] = payload_bytes
                else:
                    storage_key, payload_bytes = await self._store_content_externally(
                        c.content, c.document_id, c.chunk_number, json.dumps(c.metadata or {}), resolved_app_id
                    )
                    storage_keys[idx] = storage_key
                    if storage_key:
                        payload_sizes[idx] = payload_bytes

            await asyncio.gather(*[_store_content(idx, c) for idx, c in enumerate(valid_chunks)])
            payload_duration = time.perf_counter() - payload_start
        else:
            payload_duration = 0.0
            payload_sizes = [0 for _ in valid_chunks]

        for idx, chunk in enumerate(valid_chunks):
            binary_embeddings = self._binary_quantize(chunk.embedding)
            content_to_store = storage_keys[idx] if storage_keys[idx] else chunk.content
            if storage_keys[idx]:
                logger.debug(f"Stored chunk {chunk.document_id}-{chunk.chunk_number} externally")
            elif self.enable_external_storage and self.storage:
                logger.warning(
                    f"Failed to store chunk {chunk.document_id}-{chunk.chunk_number} externally, using database"
                )

            rows.append(
                (
                    chunk.document_id,
                    chunk.chunk_number,
                    content_to_store,
                    json.dumps(chunk.metadata or {}),
                    binary_embeddings,
                )
            )

        # Off-load blocking DB I/O to a thread so we don't block the event loop
        write_start = time.perf_counter()
        await asyncio.to_thread(self._bulk_insert_rows, rows)
        write_duration = time.perf_counter() - write_start

        self._last_store_metrics = build_store_metrics(
            chunk_payload_backend=storage_provider_name(self.storage),
            multivector_backend="postgres",
            vector_store_backend="postgres",
            chunk_payload_upload_s=payload_duration,
            chunk_payload_objects=sum(1 for key in storage_keys if key),
            chunk_payload_bytes=sum(payload_sizes),
            vector_store_write_s=write_duration,
            vector_store_rows=len(rows),
        )

        stored_ids = [f"{r[0]}-{r[1]}" for r in rows]
        logger.debug(f"{len(stored_ids)} multi-vector embeddings added in bulk")
        return True, stored_ids, self._last_store_metrics

    async def query_similar(
        self,
        query_embedding: Union[np.ndarray, torch.Tensor, List[np.ndarray], List[torch.Tensor]],
        k: int,
        doc_ids: Optional[List[str]] = None,
        app_id: Optional[str] = None,
        skip_image_content: bool = False,
    ) -> List[DocumentChunk]:
        """Find similar chunks using the max_sim function for multi-vectors."""
        # Convert query embeddings to binary format
        binary_query_embeddings = self._binary_quantize(query_embedding)

        def _bit_raw(b: Bit) -> str:
            """Return raw bit string without 'Bit(...)' wrapper"""
            s = str(b)
            # Expected formats: "Bit('1010')" or "Bit(1010)"
            if s.startswith("Bit("):
                s = s[4:-1]  # strip wrapper
                s = s.strip("'")
            return s

        bit_strings = [_bit_raw(b) for b in binary_query_embeddings]
        array_literal = "ARRAY[" + ",".join(f"B'{s}'" for s in bit_strings) + "]::bit(128)[]"

        # Start query with inlined array literal (internal usage only)
        query = (
            "SELECT id, document_id, chunk_number, content, chunk_metadata, "
            f"max_sim(embeddings, {array_literal}) AS similarity "
            "FROM multi_vector_embeddings"
        )

        params: List = []

        if doc_ids:
            placeholders = ", ".join(["%s"] * len(doc_ids))
            query += f" WHERE document_id IN ({placeholders})"
            params.extend(doc_ids)

        query += " ORDER BY similarity DESC LIMIT %s"
        params.append(k)

        with self.get_connection() as conn:
            result = conn.execute(query, tuple(params)).fetchall()

        # Convert to DocumentChunks with external storage support
        content_tasks = []
        parsed_metadata = []
        for row in result:
            content = row[3]
            metadata = self._parse_metadata(row[4])
            parsed_metadata.append(metadata)
            logger.debug(
                f"Checking content for chunk {row[1]}-{row[2]}: is_storage_key={self._is_storage_key(content)}, enable_external_storage={self.enable_external_storage}"
            )
            if self.enable_external_storage and self._is_storage_key(content):
                if skip_image_content and metadata.get("is_image"):
                    logger.debug(
                        "Skipping external image payload for chunk %s-%s (returning storage key)",
                        row[1],
                        row[2],
                    )
                    content_tasks.append(asyncio.sleep(0, result=content))
                else:
                    logger.info(f"Retrieving external content for chunk {row[1]}-{row[2]} from storage key: {content}")
                    content_tasks.append(self._retrieve_content_from_storage(content, row[4]))
            else:
                content_tasks.append(asyncio.sleep(0, result=content))

        resolved_contents = await asyncio.gather(*content_tasks, return_exceptions=True)

        chunks = []
        for row, resolved, metadata in zip(result, resolved_contents, parsed_metadata):
            content = row[3] if isinstance(resolved, Exception) else resolved

            if isinstance(resolved, Exception):
                logger.error(
                    "Failed to retrieve content from storage for chunk %s-%s: %s",
                    row[1],
                    row[2],
                    resolved,
                )
            elif content == row[3] and self.enable_external_storage and self._is_storage_key(row[3]):
                logger.warning(f"Content retrieval failed, still showing storage key: {content}")
            elif self.enable_external_storage and self._is_storage_key(row[3]):
                logger.info(f"Successfully retrieved content for chunk {row[1]}-{row[2]}, length: {len(content)}")

            chunk = DocumentChunk(
                document_id=row[1],
                chunk_number=row[2],
                content=content,
                embedding=[],  # Don't send embeddings back
                metadata=metadata,
                score=float(row[5]),  # Use the similarity score from max_sim
            )
            chunks.append(chunk)

        return chunks

        # except Exception as e:
        #     logger.error(f"Error querying similar chunks: {str(e)}")
        #     raise e
        #     return []

    async def get_chunks_by_id(
        self,
        chunk_identifiers: List[Tuple[str, int]],
        app_id: Optional[str] = None,
        skip_image_content: bool = False,
    ) -> List[DocumentChunk]:
        """
        Retrieve specific chunks by document ID and chunk number in a single database query.

        Args:
            chunk_identifiers: List of (document_id, chunk_number) tuples

        Returns:
            List of DocumentChunk objects
        """
        # try:
        if not chunk_identifiers:
            return []

        unique_identifiers = list(dict.fromkeys(chunk_identifiers))
        logger.debug(f"Batch retrieving {len(unique_identifiers)} unique chunks from multi-vector store")

        values_clause = []
        params: Dict[str, Any] = {}
        for idx, (doc_id, chunk_num) in enumerate(unique_identifiers):
            values_clause.append(f"(%(doc_id_{idx})s, %(chunk_num_{idx})s)")
            params[f"doc_id_{idx}"] = doc_id
            params[f"chunk_num_{idx}"] = chunk_num

        query = f"""
            WITH requested(document_id, chunk_number) AS (
                VALUES {', '.join(values_clause)}
            )
            SELECT m.document_id, m.chunk_number, m.content, m.chunk_metadata
            FROM multi_vector_embeddings AS m
            JOIN requested AS r
                ON m.document_id = r.document_id AND m.chunk_number = r.chunk_number
        """

        with self.get_connection() as conn:
            result = conn.execute(query, params).fetchall()

        # Convert to DocumentChunks with external storage support
        content_tasks = []
        parsed_metadata = []
        for row in result:
            content = row[2]
            metadata = self._parse_metadata(row[3])
            parsed_metadata.append(metadata)
            logger.debug(
                f"Checking content for chunk {row[0]}-{row[1]}: is_storage_key={self._is_storage_key(content)}, enable_external_storage={self.enable_external_storage}"
            )
            if self.enable_external_storage and self._is_storage_key(content):
                if skip_image_content and metadata.get("is_image"):
                    logger.debug(
                        "Skipping external image payload for chunk %s-%s (returning storage key)",
                        row[0],
                        row[1],
                    )
                    content_tasks.append(asyncio.sleep(0, result=content))
                else:
                    logger.info(f"Retrieving external content for chunk {row[0]}-{row[1]} from storage key: {content}")
                    content_tasks.append(self._retrieve_content_from_storage(content, row[3]))
            else:
                content_tasks.append(asyncio.sleep(0, result=content))

        resolved_contents = await asyncio.gather(*content_tasks, return_exceptions=True)

        chunks = []
        for row, resolved, metadata in zip(result, resolved_contents, parsed_metadata):
            content = row[2] if isinstance(resolved, Exception) else resolved

            if isinstance(resolved, Exception):
                logger.error(
                    "Failed to retrieve content from storage for chunk %s-%s: %s",
                    row[0],
                    row[1],
                    resolved,
                )
            elif content == row[2] and self.enable_external_storage and self._is_storage_key(row[2]):
                logger.warning(f"Content retrieval failed, still showing storage key: {content}")
            elif self.enable_external_storage and self._is_storage_key(row[2]):
                logger.info(f"Successfully retrieved content for chunk {row[0]}-{row[1]}, length: {len(content)}")

            chunk = DocumentChunk(
                document_id=row[0],
                chunk_number=row[1],
                content=content,
                embedding=[],  # Don't send embeddings back
                metadata=metadata,
                score=0.0,  # No relevance score for direct retrieval
            )
            chunks.append(chunk)

        logger.debug(f"Found {len(chunks)} chunks in batch retrieval from multi-vector store")
        return chunks

    async def delete_chunks_by_document_id(self, document_id: str, app_id: Optional[str] = None) -> bool:
        """
        Delete all chunks associated with a document.

        Args:
            document_id: ID of the document whose chunks should be deleted

        Returns:
            bool: True if the operation was successful, False otherwise
        """
        storage_keys: Set[str] = set()
        if self.enable_external_storage and self.storage:
            storage_keys = self._collect_storage_keys(document_id)

        try:
            # Delete all chunks for the specified document with retry logic
            query = "DELETE FROM multi_vector_embeddings WHERE document_id = %s"
            with self.get_connection() as conn:
                conn.execute(query, (document_id,))
                conn.commit()

            logger.info(f"Deleted all chunks for document {document_id} from multi-vector store")

            if storage_keys:
                await self._delete_external_storage_objects(storage_keys, document_id)

            return True

        except Exception as e:
            logger.error(f"Error deleting chunks for document {document_id} from multi-vector store: {str(e)}")
            return False

    def close(self):
        """Close the database connection."""
        # Close pool gracefully – this will close all underlying connections
        try:
            self.pool.close()
        except Exception as e:
            logger.error(f"Error closing connection pool: {e}")

    # ----------------- internal helpers -----------------

    def _bulk_insert_rows(self, rows: List[Tuple]):
        """Sync helper executed in a worker thread to avoid blocking."""
        with self.get_connection() as conn:
            # Register vector extension for this connection
            register_vector(conn)

            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO multi_vector_embeddings
                    (document_id, chunk_number, content, chunk_metadata, embeddings)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    rows,
                )
                # Single commit for all rows – very fast
                conn.commit()
