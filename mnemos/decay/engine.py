"""
Decay engine — the core scoring and pruning system.

Key design decisions:
    1. Only episodic memories decay. Semantic memories are EXEMPT.
    2. Decay follows exponential curve modulated by access frequency.
    3. Episodic patterns that recur across 3+ sessions get PROMOTED to semantic.
    4. Archived memories remain queryable but aren't injected into prompts.
    5. Deleted memories are kept only for provenance chains.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional
from collections import Counter

from mnemos.core.memory import Memory, MemoryType, MemoryScope, Provenance


@dataclass
class DecayConfig:
    """Configuration for the decay engine."""
    decay_rate: float = 0.05               # How fast episodic memories fade
    archive_threshold: float = 0.3         # Below this → archived (not injected)
    delete_threshold: float = 0.05         # Below this → soft-deleted
    promotion_count: int = 3               # Recurring pattern count to promote
    promotion_similarity: float = 0.8      # Cosine sim threshold for "same pattern"
    max_episodic_per_user: int = 200       # Hard cap to prevent unbounded growth
    frequency_boost_cap: float = 0.3       # Max boost from access frequency


class DecayEngine:
    """
    Manages the lifecycle of episodic memories.

    The decay formula:
        score = (relevance × recency_factor) + frequency_boost

    Where:
        recency_factor = exp(-decay_rate × days_since_last_access)
        frequency_boost = min(log1p(access_count) / 10, cap)

    Semantic memories pass through untouched — they are the responsibility
    of the conflict engine, not the decay engine.
    """

    def __init__(self, config: Optional[DecayConfig] = None):
        self.config = config or DecayConfig()

    def calculate_score(self, memory: Memory, now: Optional[datetime] = None) -> float:
        """
        Calculate the current decay score for an episodic memory.

        Semantic memories always return 1.0 — they don't decay.
        """
        if memory.is_semantic:
            return 1.0

        now = now or datetime.utcnow()

        # Days since last access (minimum 0)
        days_elapsed = max((now - memory.last_accessed).total_seconds() / 86400, 0)

        # Exponential decay on recency
        recency = math.exp(-self.config.decay_rate * days_elapsed)

        # Logarithmic boost from access frequency (diminishing returns)
        freq_boost = min(
            math.log1p(memory.access_count) / 10,
            self.config.frequency_boost_cap,
        )

        # Final score: base relevance × time decay + usage boost
        score = (memory.relevance_score * recency) + freq_boost

        return max(min(score, 1.0), 0.0)

    def tick(self, memories: list[Memory], now: Optional[datetime] = None) -> DecayTickResult:
        """
        Run a decay tick across all memories for a user.

        Returns a result object with lists of memories that were:
            - updated (score changed)
            - archived (dropped below archive threshold)
            - deleted (dropped below delete threshold)
            - promoted (episodic → semantic)
        """
        now = now or datetime.utcnow()
        result = DecayTickResult()

        episodic = [m for m in memories if m.is_episodic and m.is_active]
        semantic = [m for m in memories if m.is_semantic and m.is_active]

        for memory in episodic:
            old_score = memory.decay_score
            new_score = self.calculate_score(memory, now)
            memory.decay_score = new_score

            if new_score < self.config.delete_threshold:
                memory.mark_deleted()
                memory.provenance.append(Provenance(
                    source_agent="decay_engine",
                    timestamp=now,
                    operation="delete",
                    reason=f"Decay score {new_score:.3f} below delete threshold",
                ))
                result.deleted.append(memory)

            elif new_score < self.config.archive_threshold:
                if not memory.is_archived:
                    memory.archive()
                    memory.provenance.append(Provenance(
                        source_agent="decay_engine",
                        timestamp=now,
                        operation="archive",
                        reason=f"Decay score {new_score:.3f} below archive threshold",
                    ))
                    result.archived.append(memory)

            elif old_score != new_score:
                result.updated.append(memory)

        # Check for promotion: recurring episodic patterns → semantic
        promotions = self._detect_promotions(episodic, semantic, now)
        result.promoted = promotions

        return result

    def _detect_promotions(
        self,
        episodic: list[Memory],
        semantic: list[Memory],
        now: datetime,
    ) -> list[Memory]:
        """
        Detect episodic memories that should be promoted to semantic.

        Strategy: group episodic memories by tag combinations.
        If the same tag pattern appears in N+ distinct sessions (by date),
        create a semantic memory from the most recent instance.
        """
        promoted = []

        # Group by tags (frozen set for hashing)
        tag_groups: dict[frozenset, list[Memory]] = {}
        for mem in episodic:
            if mem.tags:
                key = frozenset(mem.tags)
                tag_groups.setdefault(key, []).append(mem)

        for tag_key, group in tag_groups.items():
            # Count distinct sessions (distinct days as proxy)
            session_dates = {m.created_at.date() for m in group}

            if len(session_dates) >= self.config.promotion_count:
                # Check if a semantic memory with these tags already exists
                existing = any(
                    frozenset(s.tags) == tag_key
                    for s in semantic
                    if s.tags
                )

                if not existing:
                    # Promote the most recent episodic memory
                    most_recent = max(group, key=lambda m: m.created_at)
                    promoted_memory = Memory(
                        user_id=most_recent.user_id,
                        agent_id="decay_engine",
                        content=most_recent.content,
                        memory_type=MemoryType.SEMANTIC,
                        scope=most_recent.scope,
                        tags=list(tag_key),
                        category="promoted",
                        relevance_score=1.0,
                        decay_score=1.0,
                        provenance=[Provenance(
                            source_agent="decay_engine",
                            timestamp=now,
                            operation="promote",
                            previous_memory_id=most_recent.id,
                            reason=(
                                f"Pattern appeared in {len(session_dates)} sessions "
                                f"(threshold: {self.config.promotion_count})"
                            ),
                        )],
                    )
                    promoted.append(promoted_memory)

        return promoted

    def get_injection_candidates(
        self,
        memories: list[Memory],
        token_budget: int = 800,
        avg_tokens_per_memory: int = 40,
    ) -> list[Memory]:
        """
        Select memories for prompt injection within a token budget.

        Priority order:
            1. Semantic facts (always first, ~200 tokens)
            2. Shared cross-agent context
            3. Recent high-score episodic memories (fill remaining budget)
        """
        max_memories = token_budget // avg_tokens_per_memory
        active = [m for m in memories if m.is_active]

        # Tier 1: Semantic (sorted by relevance)
        semantic = sorted(
            [m for m in active if m.is_semantic],
            key=lambda m: m.relevance_score,
            reverse=True,
        )

        # Tier 2: Shared episodic (high decay score)
        shared_episodic = sorted(
            [m for m in active if m.is_episodic and m.scope == MemoryScope.SHARED],
            key=lambda m: m.decay_score,
            reverse=True,
        )

        # Tier 3: Private episodic
        private_episodic = sorted(
            [m for m in active if m.is_episodic and m.scope == MemoryScope.PRIVATE],
            key=lambda m: m.decay_score,
            reverse=True,
        )

        # Assemble within budget
        result = []
        for pool in [semantic, shared_episodic, private_episodic]:
            for mem in pool:
                if len(result) >= max_memories:
                    break
                mem.touch()  # Record access
                result.append(mem)

        return result


@dataclass
class DecayTickResult:
    """Results from a single decay tick."""
    updated: list[Memory] = None
    archived: list[Memory] = None
    deleted: list[Memory] = None
    promoted: list[Memory] = None

    def __post_init__(self):
        self.updated = self.updated or []
        self.archived = self.archived or []
        self.deleted = self.deleted or []
        self.promoted = self.promoted or []

    @property
    def total_changes(self) -> int:
        return len(self.updated) + len(self.archived) + len(self.deleted) + len(self.promoted)

    def summary(self) -> str:
        parts = []
        if self.updated:
            parts.append(f"{len(self.updated)} updated")
        if self.archived:
            parts.append(f"{len(self.archived)} archived")
        if self.deleted:
            parts.append(f"{len(self.deleted)} deleted")
        if self.promoted:
            parts.append(f"{len(self.promoted)} promoted")
        return ", ".join(parts) if parts else "no changes"
