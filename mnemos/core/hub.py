"""
Memory hub — the central coordinator for multi-agent memory.

The hub sits between agents and storage, routing all memory operations
through the decay engine (for episodic lifecycle) and conflict engine
(for semantic contradiction resolution).

All operations are logged in the event bus for cross-agent broadcasting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Callable

from mnemos.core.memory import Memory, MemoryType, MemoryScope, Provenance
from mnemos.decay.engine import DecayEngine, DecayConfig, DecayTickResult
from mnemos.conflict.detector import ConflictDetector, ConflictCandidate
from mnemos.conflict.resolver import ConflictResolver, ResolutionResult


@dataclass
class MemoryEvent:
    """An event broadcast to all subscribed agents."""
    event_type: str        # "memory_created", "memory_updated", "conflict_resolved", "decay_tick"
    user_id: str
    source_agent: str
    memory_id: str
    timestamp: datetime
    details: dict = field(default_factory=dict)


class MemoryHub:
    """
    Central memory coordinator for multi-agent systems.

    Usage:
        hub = MemoryHub()
        hub.remember("user_123", "agent_coder", "User prefers TypeScript",
                     memory_type=MemoryType.SEMANTIC, category="preference")
        context = hub.recall("user_123", "agent_planner")
    """

    def __init__(
        self,
        decay_config: Optional[DecayConfig] = None,
        similarity_threshold: float = 0.75,
    ):
        self.decay_engine = DecayEngine(decay_config)
        self.conflict_detector = ConflictDetector(
            similarity_threshold=similarity_threshold,
        )
        self.conflict_resolver = ConflictResolver()

        # In-memory storage (swap for Postgres/Redis in production)
        self._memories: dict[str, list[Memory]] = {}  # user_id → memories
        self._agents: dict[str, AgentPermission] = {}
        self._event_log: list[MemoryEvent] = []
        self._listeners: list[Callable[[MemoryEvent], None]] = []

    # ─── Agent Registration ───────────────────────────────────────────

    def register_agent(
        self,
        agent_id: str,
        can_write: bool = True,
        can_read: bool = True,
    ) -> None:
        """Register an agent with specific permissions."""
        self._agents[agent_id] = AgentPermission(
            agent_id=agent_id,
            can_write=can_write,
            can_read=can_read,
        )

    # ─── Core Operations ─────────────────────────────────────────────

    def remember(
        self,
        user_id: str,
        agent_id: str,
        content: str,
        memory_type: MemoryType = MemoryType.SEMANTIC,
        scope: MemoryScope = MemoryScope.SHARED,
        category: str = "",
        tags: Optional[list[str]] = None,
        context_scope: str = "",
        relevance_score: float = 1.0,
        metadata: Optional[dict] = None,
    ) -> tuple[Memory, list[ResolutionResult]]:
        """
        Store a new memory, running conflict detection if semantic.

        Returns the stored memory and any conflict resolutions that occurred.
        """
        perm = self._agents.get(agent_id)
        if perm and not perm.can_write:
            raise PermissionError(f"Agent '{agent_id}' does not have write access")

        now = datetime.utcnow()
        memory = Memory(
            user_id=user_id,
            agent_id=agent_id,
            content=content,
            memory_type=memory_type,
            scope=scope,
            category=category,
            tags=tags or [],
            context_scope=context_scope,
            relevance_score=relevance_score,
            metadata=metadata or {},
            created_at=now,
            last_accessed=now,
            provenance=[Provenance(
                source_agent=agent_id,
                timestamp=now,
                operation="create",
            )],
        )

        # Run conflict detection for semantic memories
        resolutions = []
        if memory.is_semantic:
            existing = self._get_user_memories(user_id)
            conflicts = self.conflict_detector.detect(memory, existing)
            if conflicts:
                resolutions = self.conflict_resolver.resolve_all(conflicts, now)

        # Store the memory
        self._get_user_memories(user_id).append(memory)

        # Broadcast event
        self._emit(MemoryEvent(
            event_type="memory_created",
            user_id=user_id,
            source_agent=agent_id,
            memory_id=memory.id,
            timestamp=now,
            details={
                "type": memory_type.value,
                "conflicts_resolved": len(resolutions),
            },
        ))

        return memory, resolutions

    def recall(
        self,
        user_id: str,
        agent_id: str,
        token_budget: int = 800,
    ) -> list[Memory]:
        """
        Retrieve memories for prompt injection, respecting permissions.
        """
        perm = self._agents.get(agent_id)
        if perm and not perm.can_read:
            raise PermissionError(f"Agent '{agent_id}' does not have read access")

        all_memories = self._get_user_memories(user_id)

        # Filter by agent access
        accessible = [
            m for m in all_memories
            if m.scope == MemoryScope.SHARED
            or m.scope == MemoryScope.BROADCAST
            or m.agent_id == agent_id
            or agent_id in m.read_agents
        ]

        return self.decay_engine.get_injection_candidates(
            accessible, token_budget=token_budget,
        )

    def recall_all(self, user_id: str) -> list[Memory]:
        """Get all memories for a user (for benchmarking/debugging)."""
        return self._get_user_memories(user_id)

    def build_context(self, user_id: str, agent_id: str, token_budget: int = 800) -> str:
        """
        Build a formatted context string for prompt injection.

        Returns a string ready to insert into a system prompt.
        """
        memories = self.recall(user_id, agent_id, token_budget)
        if not memories:
            return ""

        lines = ["[MEMORY CONTEXT — not visible to user]"]

        semantic = [m for m in memories if m.is_semantic]
        episodic = [m for m in memories if m.is_episodic]

        if semantic:
            lines.append("FACTS:")
            for m in semantic:
                lines.append(f"  {m.to_prompt_text()}")

        if episodic:
            lines.append("RECENT:")
            for m in episodic:
                lines.append(f"  {m.to_prompt_text()}")

        lines.append("[END CONTEXT]")
        return "\n".join(lines)

    def forget(self, user_id: str, memory_id: str, agent_id: str) -> bool:
        """Explicitly delete a memory (user-initiated)."""
        memories = self._get_user_memories(user_id)
        for m in memories:
            if m.id == memory_id:
                m.mark_deleted()
                m.provenance.append(Provenance(
                    source_agent=agent_id,
                    timestamp=datetime.utcnow(),
                    operation="delete",
                    reason="User-initiated deletion",
                ))
                return True
        return False

    # ─── Decay Lifecycle ─────────────────────────────────────────────

    def run_decay_tick(self, user_id: str) -> DecayTickResult:
        """Run decay tick for a specific user's memories."""
        memories = self._get_user_memories(user_id)
        result = self.decay_engine.tick(memories)

        # Add promoted memories to storage
        for promoted in result.promoted:
            promoted.user_id = user_id
            memories.append(promoted)

        if result.total_changes > 0:
            self._emit(MemoryEvent(
                event_type="decay_tick",
                user_id=user_id,
                source_agent="decay_engine",
                memory_id="",
                timestamp=datetime.utcnow(),
                details={"summary": result.summary()},
            ))

        return result

    # ─── Event System ────────────────────────────────────────────────

    def on_event(self, listener: Callable[[MemoryEvent], None]) -> None:
        """Subscribe to memory events."""
        self._listeners.append(listener)

    def _emit(self, event: MemoryEvent) -> None:
        """Emit an event to all listeners."""
        self._event_log.append(event)
        for listener in self._listeners:
            listener(event)

    # ─── Internals ───────────────────────────────────────────────────

    def _get_user_memories(self, user_id: str) -> list[Memory]:
        if user_id not in self._memories:
            self._memories[user_id] = []
        return self._memories[user_id]

    def clear(self, user_id: Optional[str] = None) -> None:
        """Clear all memories (for testing)."""
        if user_id:
            self._memories.pop(user_id, None)
        else:
            self._memories.clear()
        self._event_log.clear()


@dataclass
class AgentPermission:
    agent_id: str
    can_write: bool = True
    can_read: bool = True
