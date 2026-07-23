"""
Storage abstraction for token mappings.

`StorageBackend` is the interface every persistence engine must
implement. `PIIService` and the tokenization engine only ever talk to
this interface, never to SQLite/Redis/etc. directly, so swapping the
backend is a one-line config change (`StorageConfig(backend=...)`)
with zero changes to calling code.

Per project scope, only `SQLiteStorageBackend` is implemented here.
Adding a Redis, in-memory, or CSV backend later means writing a new
class that implements the same six methods below and registering it
in `create_storage_backend()` — nothing else in the package changes.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional

from piiservice.config import StorageConfig
from piiservice.exceptions import StorageError
from piiservice.models import TokenRecord


class StorageBackend(ABC):
    """
    Common interface every storage engine must implement.

    All methods are namespaced by `tenant_id` to guarantee multi-tenant
    isolation at the storage layer itself (not just in calling code).
    """

    @abstractmethod
    def save_mapping(self, record: TokenRecord) -> None:
        """Persist a token -> original-value mapping."""

    @abstractmethod
    def get_mapping(self, token: str, tenant_id: str) -> Optional[TokenRecord]:
        """Look up a token. Returns None if absent or expired."""

    @abstractmethod
    def get_mapping_by_value(
        self, original_value: str, entity_type: str, tenant_id: str
    ) -> Optional[TokenRecord]:
        """
        Reverse lookup: find an existing token for a given original
        value + entity type, used to support deterministic
        tokenization (same value -> same token).
        """

    @abstractmethod
    def delete_mapping(self, token: str, tenant_id: str) -> bool:
        """Delete a mapping. Returns True if a row was actually deleted."""

    @abstractmethod
    def exists(self, token: str, tenant_id: str) -> bool:
        """True if a non-expired mapping exists for this token."""

    @abstractmethod
    def search(
        self,
        tenant_id: str,
        entity_type: Optional[str] = None,
        limit: int = 100,
    ) -> List[TokenRecord]:
        """List mappings for a tenant, optionally filtered by entity type."""

    @abstractmethod
    def clear(self, tenant_id: Optional[str] = None) -> int:
        """
        Delete all mappings for a tenant, or the entire store if
        `tenant_id` is None. Returns the number of rows deleted.
        """

    @abstractmethod
    def count(self, tenant_id: str) -> int:
        """Number of live (non-expired) mappings for a tenant."""

    @abstractmethod
    def close(self) -> None:
        """Release any underlying resources (connections, file handles)."""


class SQLiteStorageBackend(StorageBackend):
    """
    SQLite-backed implementation of `StorageBackend`.

    Chosen as the recommended lightweight production backend: zero
    external services, ACID compliant, fast indexed lookups, and
    supports concurrent readers out of the box. A single connection is
    reused per-thread (SQLite connections aren't safe to share across
    threads); a lock serializes writes since SQLite itself only allows
    one writer at a time.
    """

    def __init__(self, config: StorageConfig) -> None:
        self._config = config
        self._path = config.sqlite_path
        self._is_memory = self._path == ":memory:"
        self._local = threading.local()
        self._write_lock = threading.Lock()

        if not self._is_memory:
            parent = Path(self._path).parent
            if parent and not parent.exists():
                parent.mkdir(parents=True, exist_ok=True)

        # For :memory: databases we must keep exactly one connection
        # alive for the lifetime of the backend, since each new
        # connection to ":memory:" is a *separate*, empty database.
        if self._is_memory:
            self._memory_conn = self._new_connection()
            self._init_schema(self._memory_conn)
        else:
            conn = self._new_connection()
            self._init_schema(conn)
            conn.close()

    # -- connection management ---------------------------------------------

    def _new_connection(self) -> sqlite3.Connection:
        try:
            conn = sqlite3.connect(
                self._path,
                check_same_thread=False,
                timeout=30.0,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL" if not self._is_memory else "PRAGMA journal_mode=MEMORY")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            return conn
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to connect to SQLite at {self._path!r}: {exc}") from exc

    def _get_conn(self) -> sqlite3.Connection:
        if self._is_memory:
            return self._memory_conn
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._new_connection()
            self._local.conn = conn
        return conn

    @staticmethod
    def _init_schema(conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS token_mappings (
                tenant_id       TEXT NOT NULL,
                token           TEXT NOT NULL,
                original_value  TEXT NOT NULL,
                entity_type     TEXT NOT NULL,
                created_at      REAL NOT NULL,
                expires_at      REAL,
                metadata        TEXT NOT NULL DEFAULT '{}',
                PRIMARY KEY (tenant_id, token)
            );

            CREATE INDEX IF NOT EXISTS idx_token_mappings_value
                ON token_mappings (tenant_id, entity_type, original_value);

            CREATE INDEX IF NOT EXISTS idx_token_mappings_tenant
                ON token_mappings (tenant_id);
            """
        )
        conn.commit()

    # -- row <-> TokenRecord ------------------------------------------------

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> TokenRecord:
        return TokenRecord(
            token=row["token"],
            original_value=row["original_value"],
            entity_type=row["entity_type"],
            tenant_id=row["tenant_id"],
            created_at=row["created_at"],
            expires_at=row["expires_at"],
            metadata=json.loads(row["metadata"]) if row["metadata"] else {},
        )

    # -- StorageBackend interface --------------------------------------------

    def save_mapping(self, record: TokenRecord) -> None:
        try:
            with self._write_lock:
                conn = self._get_conn()
                conn.execute(
                    """
                    INSERT INTO token_mappings
                        (tenant_id, token, original_value, entity_type,
                         created_at, expires_at, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (tenant_id, token) DO UPDATE SET
                        original_value = excluded.original_value,
                        entity_type    = excluded.entity_type,
                        created_at     = excluded.created_at,
                        expires_at     = excluded.expires_at,
                        metadata       = excluded.metadata
                    """,
                    (
                        record.tenant_id,
                        record.token,
                        record.original_value,
                        record.entity_type,
                        record.created_at,
                        record.expires_at,
                        json.dumps(record.metadata),
                    ),
                )
                conn.commit()
        except sqlite3.Error as exc:
            raise StorageError(f"save_mapping failed: {exc}") from exc

    def get_mapping(self, token: str, tenant_id: str) -> Optional[TokenRecord]:
        try:
            conn = self._get_conn()
            cur = conn.execute(
                "SELECT * FROM token_mappings WHERE tenant_id = ? AND token = ?",
                (tenant_id, token),
            )
            row = cur.fetchone()
            if row is None:
                return None
            record = self._row_to_record(row)
            if record.is_expired():
                self.delete_mapping(token, tenant_id)
                return None
            return record
        except sqlite3.Error as exc:
            raise StorageError(f"get_mapping failed: {exc}") from exc

    def get_mapping_by_value(
        self, original_value: str, entity_type: str, tenant_id: str
    ) -> Optional[TokenRecord]:
        try:
            conn = self._get_conn()
            cur = conn.execute(
                """
                SELECT * FROM token_mappings
                WHERE tenant_id = ? AND entity_type = ? AND original_value = ?
                ORDER BY created_at ASC
                LIMIT 1
                """,
                (tenant_id, entity_type, original_value),
            )
            row = cur.fetchone()
            if row is None:
                return None
            record = self._row_to_record(row)
            if record.is_expired():
                self.delete_mapping(record.token, tenant_id)
                return None
            return record
        except sqlite3.Error as exc:
            raise StorageError(f"get_mapping_by_value failed: {exc}") from exc

    def delete_mapping(self, token: str, tenant_id: str) -> bool:
        try:
            with self._write_lock:
                conn = self._get_conn()
                cur = conn.execute(
                    "DELETE FROM token_mappings WHERE tenant_id = ? AND token = ?",
                    (tenant_id, token),
                )
                conn.commit()
                return cur.rowcount > 0
        except sqlite3.Error as exc:
            raise StorageError(f"delete_mapping failed: {exc}") from exc

    def exists(self, token: str, tenant_id: str) -> bool:
        return self.get_mapping(token, tenant_id) is not None

    def search(
        self,
        tenant_id: str,
        entity_type: Optional[str] = None,
        limit: int = 100,
    ) -> List[TokenRecord]:
        try:
            conn = self._get_conn()
            if entity_type:
                cur = conn.execute(
                    """
                    SELECT * FROM token_mappings
                    WHERE tenant_id = ? AND entity_type = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (tenant_id, entity_type, limit),
                )
            else:
                cur = conn.execute(
                    """
                    SELECT * FROM token_mappings
                    WHERE tenant_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (tenant_id, limit),
                )
            now = time.time()
            records = [self._row_to_record(row) for row in cur.fetchall()]
            return [r for r in records if not r.is_expired(now)]
        except sqlite3.Error as exc:
            raise StorageError(f"search failed: {exc}") from exc

    def clear(self, tenant_id: Optional[str] = None) -> int:
        try:
            with self._write_lock:
                conn = self._get_conn()
                if tenant_id is None:
                    cur = conn.execute("DELETE FROM token_mappings")
                else:
                    cur = conn.execute(
                        "DELETE FROM token_mappings WHERE tenant_id = ?",
                        (tenant_id,),
                    )
                conn.commit()
                return cur.rowcount
        except sqlite3.Error as exc:
            raise StorageError(f"clear failed: {exc}") from exc

    def count(self, tenant_id: str) -> int:
        try:
            conn = self._get_conn()
            cur = conn.execute(
                "SELECT COUNT(*) as c FROM token_mappings WHERE tenant_id = ?",
                (tenant_id,),
            )
            row = cur.fetchone()
            return int(row["c"]) if row else 0
        except sqlite3.Error as exc:
            raise StorageError(f"count failed: {exc}") from exc

    def close(self) -> None:
        if self._is_memory:
            self._memory_conn.close()
        else:
            conn = getattr(self._local, "conn", None)
            if conn is not None:
                conn.close()
                self._local.conn = None


def create_storage_backend(config: StorageConfig) -> StorageBackend:
    """
    Factory that builds the configured `StorageBackend`.

    This is the single place that maps `StorageConfig.backend` strings
    to concrete classes. Adding a new backend later (e.g. "redis")
    means adding one `elif` branch here.
    """
    if config.backend == "sqlite":
        return SQLiteStorageBackend(config)
    raise StorageError(f"Unsupported storage backend: {config.backend!r}")