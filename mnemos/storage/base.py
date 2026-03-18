"""
Abstract storage backend interface.

All storage backends must implement this protocol. This ensures
you can swap SQLite → Postgres → Redis without touching app code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from mnemos.core.memory import Memory


class StorageBackend(ABC):
    """Abstract interface for memory persistence."""

    @abstractmethod
    def store(self, memory: Memory) -> None:
        """Persist a single memory."""
        ...

    @abstractmethod
    def get(self, memory_id: str) -> Optional[Memory]:
        """Retrieve a memory by ID."""
        ...

    @abstractmethod
    def get_by_user(self, user_id: str, include_archived: bool = False) -> list[Memory]:
        """Get all memories for a user."""
        ...

    @abstractmethod
    def update(self, memory: Memory) -> None:
        """Update an existing memory in place."""
        ...

    @abstractmethod
    def delete(self, memory_id: str) -> bool:
        """Hard-delete a memory (use memory.mark_deleted() for soft delete)."""
        ...

    @abstractmethod
    def search_similar(
        self,
        user_id: str,
        query_embedding: list[float],
        top_k: int = 10,
        threshold: float = 0.5,
    ) -> list[tuple[Memory, float]]:
        """
        Vector similarity search. Returns (memory, score) pairs.
        Falls back to empty list if no embedding support.
        """
        ...

    @abstractmethod
    def clear(self, user_id: Optional[str] = None) -> None:
        """Clear all memories, optionally filtered by user."""
        ...

    @abstractmethod
    def count(self, user_id: Optional[str] = None) -> int:
        """Count memories, optionally filtered by user."""
        ...
