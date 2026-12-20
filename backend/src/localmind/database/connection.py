# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""SQLite connection management, transaction wrapper, and FTS5 capability check."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path


class DatabaseManager:
    """Thread-safe SQLite manager with WAL mode, foreign keys, and FTS5 detection."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._fts5_available: bool | None = None

    def connect(self) -> sqlite3.Connection:
        """Create a configured SQLite connection with foreign keys enabled."""
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
            isolation_level=None,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        return conn

    @contextmanager
    def session(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection, wrapping writes in an explicit transaction."""
        with self._lock:
            conn = self.connect()
            try:
                if write:
                    conn.execute("BEGIN IMMEDIATE;")
                yield conn
                if write and conn.in_transaction:
                    conn.execute("COMMIT;")
            except Exception:
                if write and conn.in_transaction:
                    with suppress(sqlite3.Error):
                        conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    def check_fts5_available(self) -> bool:
        """Probe whether this SQLite build supports FTS5 with BM25."""
        if self._fts5_available is not None:
            return self._fts5_available
        probe: sqlite3.Connection | None = None
        try:
            probe = sqlite3.connect(":memory:")
            probe.execute("CREATE VIRTUAL TABLE _fts5_probe USING fts5(body);")
            probe.execute("INSERT INTO _fts5_probe(body) VALUES ('hello localmind');")
            probe.execute(
                "SELECT bm25(_fts5_probe) FROM _fts5_probe WHERE _fts5_probe MATCH 'hello';"
            ).fetchall()
            self._fts5_available = True
        except sqlite3.Error:
            self._fts5_available = False
        finally:
            if probe is not None:
                probe.close()
        return self._fts5_available
