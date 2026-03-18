"""
Core memory data models.

Two fundamentally different memory types:
    - Episodic: what happened (decays over time)
    - Semantic: what is true about the user (persists, gets updated)

Every memory carries provenance — who created it, when, and why.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional


class MemoryType(str, Enum):
    """Whether a memory records an event or a fact."""
    EPISODIC = "episodic"     # Session summaries, interaction events — decays
    SEMANTIC = "semantic"     # Identity, preferences, goals — persists


class MemoryScope(str, Enum):
    """Visibility scope for multi-agent sharing."""
    PRIVATE = "private"       # Only the creating agent can read
    SHARED = "shared"         # All agents with read access
    BROADCAST = "broadcast"   # Write-once, all agents notified


class ConflictType(str, Enum):
    """Classification of how two memories contradict each other."""
    PREFERENCE_EVOLUTION = "preference_evolution"  # "Now prefers Vue over React"
    FACTUAL_CORRECTION = "factual_correction"      # "Deadline is April, not March"
    CONTEXT_DEPENDENT = "context_dependent"         # "Uses Python at work, JS for side projects"
    NO_CONFLICT = "no_conflict"


class ResolutionStrategy(str, Enum):
    """How a conflict was resolved."""
    SUPERSEDE = "supersede"       # Old archived with evolution trail
    REPLACE = "replace"           # Old deleted, new is ground truth
    COEXIST = "coexist"           # Both stored with context scoping
    UNRESOLVED = "unresolved"     # Flagged for manual review


@dataclass
class Provenance:
    """Immutable audit trail for every memory operation."""
    source_agent: str
    timestamp: datetime
    operation: str                          # "create", "update", "supersede", "delete"
    resolution: Optional[ResolutionStrategy] = None
    previous_memory_id: Optional[str] = None  # Chain to what this replaced
    confidence: float = 1.0
    reason: str = ""                        # Human-readable explanation

    def to_dict(self) -> dict:
        return {
            "source_agent": self.source_agent,
            "timestamp": self.timestamp.isoformat(),
            "operation": self.operation,
            "resolution": self.resolution.value if self.resolution else None,
            "previous_memory_id": self.previous_memory_id,
            "confidence": self.confidence,
            "reason": self.reason,
        }


@dataclass
class Memory:
    """
    A single memory unit in the Mnemos system.

    Episodic memories have decay scores that decrease over time.
    Semantic memories have no decay — they are updated or superseded,
    never forgotten.
    """

    # Identity
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str = ""
    agent_id: str = ""                     # Which agent created this

    # Content
    content: str = ""
    memory_type: MemoryType = MemoryType.EPISODIC
    scope: MemoryScope = MemoryScope.SHARED
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    # Semantic memory fields
    category: str = ""                     # "preference", "identity", "goal", "context"
    context_scope: str = ""                # For CONTEXT_DEPENDENT: "work", "personal", etc.

    # Decay engine fields (only meaningful for episodic memories)
    relevance_score: float = 1.0           # 0.0–1.0, set at creation
    decay_score: float = 1.0              # 0.0–1.0, decreases over time
    access_count: int = 0                  # How many times recalled
    last_accessed: datetime = field(default_factory=datetime.utcnow)
    created_at: datetime = field(default_factory=datetime.utcnow)

    # Multi-agent fields
    read_agents: list[str] = field(default_factory=list)   # Agents that can read
    conflict_group: Optional[str] = None   # Groups related memories for conflict detection

    # State
    is_archived: bool = False
    is_deleted: bool = False

    # Provenance chain
    provenance: list[Provenance] = field(default_factory=list)

    # Embedding (populated by storage layer)
    embedding: Optional[list[float]] = None

    def touch(self) -> None:
        """Record an access — boosts decay score for episodic memories."""
        self.access_count += 1
        self.last_accessed = datetime.utcnow()

    def archive(self) -> None:
        """Soft-archive: queryable but not injected into prompts."""
        self.is_archived = True

    def mark_deleted(self) -> None:
        """Soft-delete: kept for provenance trail only."""
        self.is_deleted = True

    @property
    def is_active(self) -> bool:
        """Whether this memory should be considered for prompt injection."""
        return not self.is_archived and not self.is_deleted

    @property
    def is_semantic(self) -> bool:
        return self.memory_type == MemoryType.SEMANTIC

    @property
    def is_episodic(self) -> bool:
        return self.memory_type == MemoryType.EPISODIC

    def to_prompt_text(self) -> str:
        """Format this memory for injection into an LLM prompt."""
        prefix = f"[{self.category}]" if self.category else f"[{self.memory_type.value}]"
        scope_tag = f" (context: {self.context_scope})" if self.context_scope else ""
        return f"{prefix} {self.content}{scope_tag}"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "agent_id": self.agent_id,
            "content": self.content,
            "memory_type": self.memory_type.value,
            "scope": self.scope.value,
            "tags": self.tags,
            "metadata": self.metadata,
            "category": self.category,
            "context_scope": self.context_scope,
            "relevance_score": self.relevance_score,
            "decay_score": self.decay_score,
            "access_count": self.access_count,
            "last_accessed": self.last_accessed.isoformat(),
            "created_at": self.created_at.isoformat(),
            "read_agents": self.read_agents,
            "is_archived": self.is_archived,
            "is_deleted": self.is_deleted,
            "provenance": [p.to_dict() for p in self.provenance],
        }
