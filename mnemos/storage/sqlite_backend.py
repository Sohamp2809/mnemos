"""
SQLite storage backend — for development, testing, and single-machine deployments.

Schema mirrors the Memory dataclass fields. Embeddings stored as JSON blobs.
For production multi-agent deployments, use the Postgres backend instead.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

from mnemos.core.memory import (
    Memory, MemoryType, MemoryScope, Provenance, ResolutionStrategy,
)
from mnemos.storage.base import StorageBackend


class SQLiteBackend(StorageBackend):
    """
    SQLite-backed storage for Mnemos memories.

    Usage:
        backend = SQLiteBackend("mnemos.db")  # file-based
        backend = SQLiteBackend(":memory:")    # in-memory for tests
    """

    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                content TEXT NOT NULL,
                memory_type TEXT NOT NULL,
                scope TEXT NOT NULL,
                tags TEXT DEFAULT '[]',
                metadata TEXT DEFAULT '{}',
                category TEXT DEFAULT '',
                context_scope TEXT DEFAULT '',
                relevance_score REAL DEFAULT 1.0,
                decay_score REAL DEFAULT 1.0,
                access_count INTEGER DEFAULT 0,
                last_accessed TEXT,
                created_at TEXT,
                read_agents TEXT DEFAULT '[]',
                conflict_group TEXT,
                is_archived INTEGER DEFAULT 0,
                is_deleted INTEGER DEFAULT 0,
                provenance TEXT DEFAULT '[]',
                embedding TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_memories_user ON memories(user_id);
            CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(memory_type);
            CREATE INDEX IF NOT EXISTS idx_memories_agent ON memories(agent_id);
            CREATE INDEX IF NOT EXISTS idx_memories_active ON memories(is_archived, is_deleted);

            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                user_id TEXT NOT NULL,
                source_agent TEXT NOT NULL,
                memory_id TEXT,
                timestamp TEXT NOT NULL,
                details TEXT DEFAULT '{}'
            );

            CREATE INDEX IF NOT EXISTS idx_events_user ON events(user_id);
        """)
        self.conn.commit()

    def store(self, memory: Memory) -> None:
        self.conn.execute("""
            INSERT OR REPLACE INTO memories
            (id, user_id, agent_id, content, memory_type, scope, tags,
             metadata, category, context_scope, relevance_score, decay_score,
             access_count, last_accessed, created_at, read_agents,
             conflict_group, is_archived, is_deleted, provenance, embedding)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, self._memory_to_row(memory))
        self.conn.commit()

    def get(self, memory_id: str) -> Optional[Memory]:
        row = self.conn.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        return self._row_to_memory(row) if row else None

    def get_by_user(self, user_id: str, include_archived: bool = False) -> list[Memory]:
        if include_archived:
            rows = self.conn.execute(
                "SELECT * FROM memories WHERE user_id = ? AND is_deleted = 0",
                (user_id,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM memories WHERE user_id = ? AND is_archived = 0 AND is_deleted = 0",
                (user_id,),
            ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def update(self, memory: Memory) -> None:
        self.store(memory)  # INSERT OR REPLACE handles updates

    def delete(self, memory_id: str) -> bool:
        cursor = self.conn.execute(
            "DELETE FROM memories WHERE id = ?", (memory_id,)
        )
        self.conn.commit()
        return cursor.rowcount > 0

    def search_similar(
        self,
        user_id: str,
        query_embedding: list[float],
        top_k: int = 10,
        threshold: float = 0.5,
    ) -> list[tuple[Memory, float]]:
        """
        Brute-force cosine similarity search.
        For production, use pgvector or a dedicated vector DB.
        """
        rows = self.conn.execute(
            "SELECT * FROM memories WHERE user_id = ? AND embedding IS NOT NULL "
            "AND is_deleted = 0",
            (user_id,),
        ).fetchall()

        results = []
        for row in rows:
            memory = self._row_to_memory(row)
            if memory.embedding:
                sim = self._cosine_similarity(query_embedding, memory.embedding)
                if sim >= threshold:
                    results.append((memory, sim))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def clear(self, user_id: Optional[str] = None) -> None:
        if user_id:
            self.conn.execute("DELETE FROM memories WHERE user_id = ?", (user_id,))
            self.conn.execute("DELETE FROM events WHERE user_id = ?", (user_id,))
        else:
            self.conn.execute("DELETE FROM memories")
            self.conn.execute("DELETE FROM events")
        self.conn.commit()

    def count(self, user_id: Optional[str] = None) -> int:
        if user_id:
            row = self.conn.execute(
                "SELECT COUNT(*) FROM memories WHERE user_id = ?", (user_id,)
            ).fetchone()
        else:
            row = self.conn.execute("SELECT COUNT(*) FROM memories").fetchone()
        return row[0] if row else 0

    # ─── Serialization ───────────────────────────────────────────────

    def _memory_to_row(self, m: Memory) -> tuple:
        return (
            m.id, m.user_id, m.agent_id, m.content,
            m.memory_type.value, m.scope.value,
            json.dumps(m.tags), json.dumps(m.metadata),
            m.category, m.context_scope,
            m.relevance_score, m.decay_score, m.access_count,
            m.last_accessed.isoformat(), m.created_at.isoformat(),
            json.dumps(m.read_agents), m.conflict_group,
            int(m.is_archived), int(m.is_deleted),
            json.dumps([p.to_dict() for p in m.provenance]),
            json.dumps(m.embedding) if m.embedding else None,
        )

    def _row_to_memory(self, row: sqlite3.Row) -> Memory:
        provenance_data = json.loads(row["provenance"] or "[]")
        provenance = [
            Provenance(
                source_agent=p["source_agent"],
                timestamp=datetime.fromisoformat(p["timestamp"]),
                operation=p["operation"],
                resolution=ResolutionStrategy(p["resolution"]) if p.get("resolution") else None,
                previous_memory_id=p.get("previous_memory_id"),
                confidence=p.get("confidence", 1.0),
                reason=p.get("reason", ""),
            )
            for p in provenance_data
        ]

        embedding = json.loads(row["embedding"]) if row["embedding"] else None

        return Memory(
            id=row["id"],
            user_id=row["user_id"],
            agent_id=row["agent_id"],
            content=row["content"],
            memory_type=MemoryType(row["memory_type"]),
            scope=MemoryScope(row["scope"]),
            tags=json.loads(row["tags"] or "[]"),
            metadata=json.loads(row["metadata"] or "{}"),
            category=row["category"] or "",
            context_scope=row["context_scope"] or "",
            relevance_score=row["relevance_score"],
            decay_score=row["decay_score"],
            access_count=row["access_count"],
            last_accessed=datetime.fromisoformat(row["last_accessed"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            read_agents=json.loads(row["read_agents"] or "[]"),
            conflict_group=row["conflict_group"],
            is_archived=bool(row["is_archived"]),
            is_deleted=bool(row["is_deleted"]),
            provenance=provenance,
            embedding=embedding,
        )

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        if len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def close(self) -> None:
        self.conn.close()
