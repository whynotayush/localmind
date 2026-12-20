# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""SQLite persistence layer."""

from localmind.database.connection import DatabaseManager
from localmind.database.migrations import recover_interrupted_jobs, run_migrations, utc_now_iso
from localmind.database.repositories import (
    ChunkRecord,
    CollectionRecord,
    ConversationRecord,
    DocumentRecord,
    EmbeddingMetaRecord,
    IndexingJobRecord,
    MessageRecord,
    Repository,
)

__all__ = [
    "ChunkRecord",
    "CollectionRecord",
    "ConversationRecord",
    "DatabaseManager",
    "DocumentRecord",
    "EmbeddingMetaRecord",
    "IndexingJobRecord",
    "MessageRecord",
    "Repository",
    "recover_interrupted_jobs",
    "run_migrations",
    "utc_now_iso",
]
