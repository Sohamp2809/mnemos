"""
Conflict resolver — applies the right resolution strategy per conflict type.

Three distinct strategies:
    1. SUPERSEDE (preference evolution): Archive old, keep trail
    2. REPLACE (factual correction): Delete old, new is truth
    3. COEXIST (context dependent): Both stay, tagged with scope

Each resolution is logged with full provenance.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from mnemos.core.memory import (
    Memory,
    ConflictType,
    ResolutionStrategy,
    Provenance,
)
from mnemos.conflict.detector import ConflictCandidate


@dataclass
class ResolutionResult:
    """Outcome of resolving a single conflict."""
    new_memory: Memory
    old_memory: Memory
    strategy: ResolutionStrategy
    conflict_type: ConflictType
    changes: list[str]  # Human-readable description of what changed

    def summary(self) -> str:
        return (
            f"[{self.strategy.value}] {self.conflict_type.value}: "
            f"{'; '.join(self.changes)}"
        )


class ConflictResolver:
    """
    Resolves detected conflicts between memories.

    The mapping from conflict type to strategy is fixed by design:
        - PREFERENCE_EVOLUTION → SUPERSEDE
        - FACTUAL_CORRECTION  → REPLACE
        - CONTEXT_DEPENDENT   → COEXIST

    This is deliberate: the conflict *type* determines the strategy,
    not the other way around. Letting users configure arbitrary mappings
    leads to data loss (e.g., replacing context-dependent facts).
    """

    # Fixed mapping — this is the core design decision
    STRATEGY_MAP = {
        ConflictType.PREFERENCE_EVOLUTION: ResolutionStrategy.SUPERSEDE,
        ConflictType.FACTUAL_CORRECTION: ResolutionStrategy.REPLACE,
        ConflictType.CONTEXT_DEPENDENT: ResolutionStrategy.COEXIST,
    }

    def resolve(
        self,
        candidate: ConflictCandidate,
        now: Optional[datetime] = None,
    ) -> ResolutionResult:
        """
        Resolve a single conflict between two memories.

        Returns a ResolutionResult describing what happened.
        The caller is responsible for persisting the changes.
        """
        now = now or datetime.utcnow()
        strategy = self.STRATEGY_MAP.get(
            candidate.conflict_type,
            ResolutionStrategy.UNRESOLVED,
        )

        if strategy == ResolutionStrategy.SUPERSEDE:
            return self._supersede(candidate, now)
        elif strategy == ResolutionStrategy.REPLACE:
            return self._replace(candidate, now)
        elif strategy == ResolutionStrategy.COEXIST:
            return self._coexist(candidate, now)
        else:
            return self._flag_unresolved(candidate, now)

    def resolve_all(
        self,
        candidates: list[ConflictCandidate],
        now: Optional[datetime] = None,
    ) -> list[ResolutionResult]:
        """Resolve all detected conflicts."""
        return [self.resolve(c, now) for c in candidates]

    def _supersede(
        self,
        candidate: ConflictCandidate,
        now: datetime,
    ) -> ResolutionResult:
        """
        PREFERENCE_EVOLUTION → SUPERSEDE

        The old memory is archived (not deleted) because the evolution
        trail is valuable: "used React → now uses Vue → now uses Svelte"
        tells future agents about how the user's preferences evolve.
        """
        old = candidate.existing_memory
        new = candidate.new_memory

        # Archive the old memory
        old.archive()
        old.provenance.append(Provenance(
            source_agent=new.agent_id,
            timestamp=now,
            operation="supersede",
            resolution=ResolutionStrategy.SUPERSEDE,
            previous_memory_id=None,
            reason=f"Superseded by preference evolution: '{new.content}'",
        ))

        # Link new memory to old for trail
        new.provenance.append(Provenance(
            source_agent=new.agent_id,
            timestamp=now,
            operation="create",
            resolution=ResolutionStrategy.SUPERSEDE,
            previous_memory_id=old.id,
            reason=f"Supersedes previous: '{old.content}'",
        ))

        # Copy evolution metadata
        new.metadata["supersedes"] = old.id
        new.metadata["evolution_chain"] = old.metadata.get("evolution_chain", []) + [old.id]

        return ResolutionResult(
            new_memory=new,
            old_memory=old,
            strategy=ResolutionStrategy.SUPERSEDE,
            conflict_type=candidate.conflict_type,
            changes=[
                f"Archived old: '{old.content}'",
                f"New active: '{new.content}'",
                f"Evolution chain length: {len(new.metadata['evolution_chain'])}",
            ],
        )

    def _replace(
        self,
        candidate: ConflictCandidate,
        now: datetime,
    ) -> ResolutionResult:
        """
        FACTUAL_CORRECTION → REPLACE

        The old memory is marked deleted because it was simply wrong.
        We keep the provenance trail for auditability, but the old
        content should never surface again.
        """
        old = candidate.existing_memory
        new = candidate.new_memory

        # Mark old as deleted
        old.mark_deleted()
        old.provenance.append(Provenance(
            source_agent=new.agent_id,
            timestamp=now,
            operation="delete",
            resolution=ResolutionStrategy.REPLACE,
            reason=f"Replaced by factual correction: '{new.content}'",
        ))

        # Record the replacement in new memory
        new.provenance.append(Provenance(
            source_agent=new.agent_id,
            timestamp=now,
            operation="create",
            resolution=ResolutionStrategy.REPLACE,
            previous_memory_id=old.id,
            reason=f"Corrects previous fact: '{old.content}'",
        ))

        new.metadata["replaces"] = old.id

        return ResolutionResult(
            new_memory=new,
            old_memory=old,
            strategy=ResolutionStrategy.REPLACE,
            conflict_type=candidate.conflict_type,
            changes=[
                f"Deleted incorrect: '{old.content}'",
                f"New ground truth: '{new.content}'",
            ],
        )

    def _coexist(
        self,
        candidate: ConflictCandidate,
        now: datetime,
    ) -> ResolutionResult:
        """
        CONTEXT_DEPENDENT → COEXIST

        Both memories remain active, but each is tagged with its context
        scope so the prompt assembler can inject the right one based on
        the current conversation context.
        """
        old = candidate.existing_memory
        new = candidate.new_memory

        # Ensure both have context scopes
        if not old.context_scope:
            old.context_scope = "general"
        if not new.context_scope:
            new.context_scope = "general"

        # Link them as a conflict group
        group_id = old.conflict_group or new.id
        old.conflict_group = group_id
        new.conflict_group = group_id

        # Record the coexistence
        note = Provenance(
            source_agent=new.agent_id,
            timestamp=now,
            operation="coexist",
            resolution=ResolutionStrategy.COEXIST,
            reason=(
                f"Context-dependent: '{old.content}' ({old.context_scope}) "
                f"coexists with '{new.content}' ({new.context_scope})"
            ),
        )
        old.provenance.append(note)
        new.provenance.append(note)

        return ResolutionResult(
            new_memory=new,
            old_memory=old,
            strategy=ResolutionStrategy.COEXIST,
            conflict_type=candidate.conflict_type,
            changes=[
                f"Both active — '{old.content}' (scope: {old.context_scope})",
                f"Both active — '{new.content}' (scope: {new.context_scope})",
                f"Conflict group: {group_id}",
            ],
        )

    def _flag_unresolved(
        self,
        candidate: ConflictCandidate,
        now: datetime,
    ) -> ResolutionResult:
        """Flag a conflict that couldn't be auto-resolved."""
        new = candidate.new_memory
        old = candidate.existing_memory

        new.metadata["unresolved_conflict_with"] = old.id
        old.metadata["unresolved_conflict_with"] = new.id

        return ResolutionResult(
            new_memory=new,
            old_memory=old,
            strategy=ResolutionStrategy.UNRESOLVED,
            conflict_type=candidate.conflict_type,
            changes=[
                f"UNRESOLVED: '{old.content}' vs '{new.content}'",
                "Flagged for manual review",
            ],
        )
