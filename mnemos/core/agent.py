"""
Agent — the developer-facing interface for interacting with the memory hub.

This is what developers import and use in their agent code.
"""

from __future__ import annotations

from typing import Optional

from mnemos.core.memory import Memory, MemoryType, MemoryScope
from mnemos.core.hub import MemoryHub
from mnemos.conflict.resolver import ResolutionResult


class Agent:
    """
    A named agent connected to a MemoryHub.

    Usage:
        hub = MemoryHub()
        coder = Agent("coder", hub, write=True, read=True)

        # Store a memory
        coder.remember("user_123", "User prefers TypeScript",
                       category="preference")

        # Recall context for prompt injection
        context = coder.build_context("user_123", token_budget=800)
    """

    def __init__(
        self,
        agent_id: str,
        hub: MemoryHub,
        write: bool = True,
        read: bool = True,
    ):
        self.agent_id = agent_id
        self.hub = hub
        self.hub.register_agent(agent_id, can_write=write, can_read=read)

    def remember(
        self,
        user_id: str,
        content: str,
        memory_type: MemoryType = MemoryType.SEMANTIC,
        scope: MemoryScope = MemoryScope.SHARED,
        category: str = "",
        tags: Optional[list[str]] = None,
        context_scope: str = "",
        relevance_score: float = 1.0,
    ) -> tuple[Memory, list[ResolutionResult]]:
        """
        Store a memory through the hub.

        Semantic memories will trigger conflict detection automatically.
        Returns the stored memory and any conflict resolutions.
        """
        return self.hub.remember(
            user_id=user_id,
            agent_id=self.agent_id,
            content=content,
            memory_type=memory_type,
            scope=scope,
            category=category,
            tags=tags,
            context_scope=context_scope,
            relevance_score=relevance_score,
        )

    def recall(
        self,
        user_id: str,
        token_budget: int = 800,
    ) -> list[Memory]:
        """Recall memories for this agent, filtered by permissions."""
        return self.hub.recall(user_id, self.agent_id, token_budget)

    def build_context(self, user_id: str, token_budget: int = 800) -> str:
        """Build formatted context string for prompt injection."""
        return self.hub.build_context(user_id, self.agent_id, token_budget)

    def forget(self, user_id: str, memory_id: str) -> bool:
        """Explicitly delete a memory."""
        return self.hub.forget(user_id, memory_id, self.agent_id)
