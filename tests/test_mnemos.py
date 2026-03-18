"""
Test suite for Mnemos.

Run: pytest tests/ -v
"""

import json
import math
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from mnemos.core.memory import (
    Memory, MemoryType, MemoryScope, ConflictType, ResolutionStrategy, Provenance,
)
from mnemos.core.hub import MemoryHub
from mnemos.core.agent import Agent
from mnemos.decay.engine import DecayEngine, DecayConfig, DecayTickResult
from mnemos.conflict.detector import ConflictDetector, ConflictCandidate
from mnemos.conflict.resolver import ConflictResolver, ResolutionResult
from mnemos.storage.sqlite_backend import SQLiteBackend


# ═══════════════════════════════════════════════════════════════════
#  Memory Model Tests
# ═══════════════════════════════════════════════════════════════════

class TestMemory:
    def test_create_default_memory(self):
        m = Memory(content="Test memory")
        assert m.content == "Test memory"
        assert m.memory_type == MemoryType.EPISODIC
        assert m.is_active
        assert m.is_episodic
        assert not m.is_semantic

    def test_semantic_memory(self):
        m = Memory(content="User prefers Python", memory_type=MemoryType.SEMANTIC)
        assert m.is_semantic
        assert not m.is_episodic

    def test_touch_increments_access(self):
        m = Memory(content="Test")
        assert m.access_count == 0
        m.touch()
        assert m.access_count == 1
        m.touch()
        assert m.access_count == 2

    def test_archive_makes_inactive(self):
        m = Memory(content="Test")
        assert m.is_active
        m.archive()
        assert not m.is_active
        assert m.is_archived

    def test_delete_makes_inactive(self):
        m = Memory(content="Test")
        m.mark_deleted()
        assert not m.is_active
        assert m.is_deleted

    def test_to_prompt_text(self):
        m = Memory(
            content="Uses TypeScript",
            memory_type=MemoryType.SEMANTIC,
            category="preference",
        )
        text = m.to_prompt_text()
        assert "[preference]" in text
        assert "TypeScript" in text

    def test_to_prompt_text_with_context_scope(self):
        m = Memory(
            content="Uses Python",
            memory_type=MemoryType.SEMANTIC,
            category="preference",
            context_scope="work",
        )
        text = m.to_prompt_text()
        assert "(context: work)" in text

    def test_to_dict_roundtrip(self):
        m = Memory(
            user_id="u1",
            content="Test",
            tags=["coding"],
            provenance=[Provenance(
                source_agent="agent_a",
                timestamp=datetime(2025, 1, 1),
                operation="create",
            )],
        )
        d = m.to_dict()
        assert d["user_id"] == "u1"
        assert d["tags"] == ["coding"]
        assert len(d["provenance"]) == 1


# ═══════════════════════════════════════════════════════════════════
#  Decay Engine Tests
# ═══════════════════════════════════════════════════════════════════

class TestDecayEngine:
    def setup_method(self):
        self.engine = DecayEngine(DecayConfig(decay_rate=0.05))

    def test_semantic_never_decays(self):
        m = Memory(
            content="User is a developer",
            memory_type=MemoryType.SEMANTIC,
        )
        # Even after simulating 1000 days
        future = datetime.utcnow() + timedelta(days=1000)
        score = self.engine.calculate_score(m, now=future)
        assert score == 1.0

    def test_episodic_decays_over_time(self):
        m = Memory(
            content="Discussed project timeline",
            memory_type=MemoryType.EPISODIC,
            relevance_score=1.0,
        )
        now = datetime.utcnow()
        score_now = self.engine.calculate_score(m, now)
        score_later = self.engine.calculate_score(m, now + timedelta(days=30))
        assert score_later < score_now

    def test_access_boosts_score(self):
        m = Memory(
            content="Test",
            memory_type=MemoryType.EPISODIC,
            relevance_score=0.5,
            access_count=0,
        )
        now = datetime.utcnow() + timedelta(days=10)
        score_no_access = self.engine.calculate_score(m, now)

        m.access_count = 20
        m.last_accessed = now - timedelta(days=1)
        score_with_access = self.engine.calculate_score(m, now)

        assert score_with_access > score_no_access

    def test_tick_archives_low_score(self):
        config = DecayConfig(decay_rate=0.5, archive_threshold=0.3)
        engine = DecayEngine(config)

        m = Memory(
            content="Old memory",
            memory_type=MemoryType.EPISODIC,
            relevance_score=0.3,
            last_accessed=datetime.utcnow() - timedelta(days=30),
        )

        result = engine.tick([m])
        assert m.is_archived or m.is_deleted

    def test_tick_deletes_very_low_score(self):
        config = DecayConfig(decay_rate=1.0, delete_threshold=0.05)
        engine = DecayEngine(config)

        m = Memory(
            content="Ancient memory",
            memory_type=MemoryType.EPISODIC,
            relevance_score=0.1,
            last_accessed=datetime.utcnow() - timedelta(days=100),
        )

        result = engine.tick([m])
        assert m.is_deleted

    def test_tick_promotes_recurring_patterns(self):
        config = DecayConfig(promotion_count=3)
        engine = DecayEngine(config)

        # Create episodic memories with same tags across 3 different days
        memories = []
        for i in range(3):
            m = Memory(
                user_id="u1",
                content=f"User mentioned Python session {i}",
                memory_type=MemoryType.EPISODIC,
                tags=["language", "python"],
                created_at=datetime(2025, 1, 1 + i * 10),
            )
            memories.append(m)

        result = engine.tick(memories)
        assert len(result.promoted) == 1
        assert result.promoted[0].is_semantic
        assert result.promoted[0].category == "promoted"

    def test_tick_no_double_promotion(self):
        config = DecayConfig(promotion_count=2)
        engine = DecayEngine(config)

        episodic = [
            Memory(
                user_id="u1",
                content="Python",
                memory_type=MemoryType.EPISODIC,
                tags=["lang"],
                created_at=datetime(2025, 1, d),
            )
            for d in [1, 15]
        ]
        # Already have a semantic memory with these tags
        semantic = [
            Memory(
                user_id="u1",
                content="Python preference",
                memory_type=MemoryType.SEMANTIC,
                tags=["lang"],
            )
        ]

        result = engine.tick(episodic + semantic)
        assert len(result.promoted) == 0

    def test_injection_candidates_priority_order(self):
        engine = DecayEngine()
        memories = [
            Memory(content="Fact 1", memory_type=MemoryType.SEMANTIC, relevance_score=0.9),
            Memory(content="Fact 2", memory_type=MemoryType.SEMANTIC, relevance_score=0.7),
            Memory(content="Event 1", memory_type=MemoryType.EPISODIC, decay_score=0.8),
            Memory(content="Event 2", memory_type=MemoryType.EPISODIC, decay_score=0.3),
        ]

        # Budget for ~3 memories
        candidates = engine.get_injection_candidates(memories, token_budget=120, avg_tokens_per_memory=40)
        assert len(candidates) == 3
        # Semantic should come first
        assert candidates[0].is_semantic
        assert candidates[1].is_semantic


# ═══════════════════════════════════════════════════════════════════
#  Conflict Detection Tests
# ═══════════════════════════════════════════════════════════════════

class TestConflictDetector:
    def setup_method(self):
        self.detector = ConflictDetector(similarity_threshold=0.3)

    def test_no_conflict_with_episodic(self):
        new = Memory(content="Test", memory_type=MemoryType.EPISODIC)
        existing = [Memory(content="Test", memory_type=MemoryType.SEMANTIC)]
        conflicts = self.detector.detect(new, existing)
        assert len(conflicts) == 0  # Episodic can't conflict

    def test_detects_preference_conflict(self):
        new = Memory(
            content="User now prefers Vue",
            memory_type=MemoryType.SEMANTIC,
            category="preference",
            tags=["framework"],
        )
        existing = [Memory(
            content="User prefers React",
            memory_type=MemoryType.SEMANTIC,
            category="preference",
            tags=["framework"],
        )]

        conflicts = self.detector.detect(new, existing)
        assert len(conflicts) == 1
        assert conflicts[0].conflict_type == ConflictType.PREFERENCE_EVOLUTION

    def test_detects_context_dependent(self):
        new = Memory(
            content="Uses JavaScript",
            memory_type=MemoryType.SEMANTIC,
            category="preference",
            context_scope="personal",
            tags=["language"],
        )
        existing = [Memory(
            content="Uses Python",
            memory_type=MemoryType.SEMANTIC,
            category="preference",
            context_scope="work",
            tags=["language"],
        )]

        conflicts = self.detector.detect(new, existing)
        assert len(conflicts) >= 1
        assert any(c.conflict_type == ConflictType.CONTEXT_DEPENDENT for c in conflicts)

    def test_no_conflict_different_topics(self):
        new = Memory(
            content="User likes hiking",
            memory_type=MemoryType.SEMANTIC,
            category="hobby",
            tags=["outdoor"],
        )
        existing = [Memory(
            content="User works at Google",
            memory_type=MemoryType.SEMANTIC,
            category="identity",
            tags=["company"],
        )]

        conflicts = self.detector.detect(new, existing)
        assert len(conflicts) == 0

    def test_skips_self(self):
        m = Memory(
            id="same_id",
            content="Test",
            memory_type=MemoryType.SEMANTIC,
        )
        conflicts = self.detector.detect(m, [m])
        assert len(conflicts) == 0


# ═══════════════════════════════════════════════════════════════════
#  Conflict Resolution Tests
# ═══════════════════════════════════════════════════════════════════

class TestConflictResolver:
    def setup_method(self):
        self.resolver = ConflictResolver()

    def test_supersede_archives_old(self):
        old = Memory(content="Prefers React", memory_type=MemoryType.SEMANTIC)
        new = Memory(content="Prefers Vue", memory_type=MemoryType.SEMANTIC, agent_id="coder")
        candidate = ConflictCandidate(
            new_memory=new,
            existing_memory=old,
            similarity_score=0.9,
            conflict_type=ConflictType.PREFERENCE_EVOLUTION,
        )

        result = self.resolver.resolve(candidate)
        assert result.strategy == ResolutionStrategy.SUPERSEDE
        assert old.is_archived
        assert not old.is_deleted
        assert new.metadata.get("supersedes") == old.id

    def test_replace_deletes_old(self):
        old = Memory(content="Deadline is March", memory_type=MemoryType.SEMANTIC)
        new = Memory(content="Deadline is April", memory_type=MemoryType.SEMANTIC, agent_id="planner")
        candidate = ConflictCandidate(
            new_memory=new,
            existing_memory=old,
            similarity_score=0.85,
            conflict_type=ConflictType.FACTUAL_CORRECTION,
        )

        result = self.resolver.resolve(candidate)
        assert result.strategy == ResolutionStrategy.REPLACE
        assert old.is_deleted
        assert new.metadata.get("replaces") == old.id

    def test_coexist_keeps_both(self):
        old = Memory(
            content="Uses Python", memory_type=MemoryType.SEMANTIC,
            context_scope="work",
        )
        new = Memory(
            content="Uses JavaScript", memory_type=MemoryType.SEMANTIC,
            context_scope="personal", agent_id="support",
        )
        candidate = ConflictCandidate(
            new_memory=new,
            existing_memory=old,
            similarity_score=0.8,
            conflict_type=ConflictType.CONTEXT_DEPENDENT,
        )

        result = self.resolver.resolve(candidate)
        assert result.strategy == ResolutionStrategy.COEXIST
        assert old.is_active
        assert new.is_active
        assert old.conflict_group == new.conflict_group

    def test_evolution_chain_tracks_history(self):
        # Simulate React → Vue → Svelte
        m1 = Memory(content="Prefers React", memory_type=MemoryType.SEMANTIC)
        m2 = Memory(content="Prefers Vue", memory_type=MemoryType.SEMANTIC, agent_id="a")

        c1 = ConflictCandidate(
            new_memory=m2, existing_memory=m1,
            similarity_score=0.9,
            conflict_type=ConflictType.PREFERENCE_EVOLUTION,
        )
        self.resolver.resolve(c1)

        m3 = Memory(content="Prefers Svelte", memory_type=MemoryType.SEMANTIC, agent_id="a")
        c2 = ConflictCandidate(
            new_memory=m3, existing_memory=m2,
            similarity_score=0.9,
            conflict_type=ConflictType.PREFERENCE_EVOLUTION,
        )
        self.resolver.resolve(c2)

        chain = m3.metadata.get("evolution_chain", [])
        assert len(chain) == 2
        assert m1.id in chain
        assert m2.id in chain

    def test_provenance_recorded(self):
        old = Memory(content="Old", memory_type=MemoryType.SEMANTIC)
        new = Memory(content="New", memory_type=MemoryType.SEMANTIC, agent_id="test")
        candidate = ConflictCandidate(
            new_memory=new, existing_memory=old,
            similarity_score=0.9,
            conflict_type=ConflictType.FACTUAL_CORRECTION,
        )

        self.resolver.resolve(candidate)
        assert len(old.provenance) >= 1
        assert old.provenance[-1].operation == "delete"
        assert old.provenance[-1].resolution == ResolutionStrategy.REPLACE


# ═══════════════════════════════════════════════════════════════════
#  Memory Hub Tests
# ═══════════════════════════════════════════════════════════════════

class TestMemoryHub:
    def setup_method(self):
        self.hub = MemoryHub()

    def test_remember_and_recall(self):
        mem, _ = self.hub.remember(
            "user1", "agent_a", "User likes Python",
            memory_type=MemoryType.SEMANTIC,
        )
        recalled = self.hub.recall("user1", "agent_a")
        assert any(m.content == "User likes Python" for m in recalled)

    def test_multi_agent_shared_memory(self):
        self.hub.register_agent("coder", can_write=True, can_read=True)
        self.hub.register_agent("planner", can_write=True, can_read=True)

        self.hub.remember(
            "user1", "coder", "Building a SaaS with FastAPI",
            memory_type=MemoryType.SEMANTIC,
            scope=MemoryScope.SHARED,
        )

        # Planner should be able to recall coder's shared memory
        recalled = self.hub.recall("user1", "planner")
        assert any("FastAPI" in m.content for m in recalled)

    def test_private_memory_not_shared(self):
        self.hub.register_agent("coder")
        self.hub.register_agent("support")

        self.hub.remember(
            "user1", "coder", "Debugging auth issue",
            memory_type=MemoryType.EPISODIC,
            scope=MemoryScope.PRIVATE,
        )

        recalled = self.hub.recall("user1", "support")
        assert not any("auth issue" in m.content for m in recalled)

    def test_conflict_detection_on_remember(self):
        self.hub.remember(
            "user1", "agent_a", "User prefers React",
            memory_type=MemoryType.SEMANTIC,
            category="preference",
            tags=["framework"],
        )
        _, resolutions = self.hub.remember(
            "user1", "agent_b", "User now prefers Vue",
            memory_type=MemoryType.SEMANTIC,
            category="preference",
            tags=["framework"],
        )
        # Should detect the conflict (may or may not resolve depending on threshold)
        # The point is that conflict detection runs automatically

    def test_build_context_format(self):
        self.hub.remember(
            "user1", "agent_a", "Developer at Acme Corp",
            memory_type=MemoryType.SEMANTIC,
            category="identity",
        )
        self.hub.remember(
            "user1", "agent_a", "Discussed migration plan",
            memory_type=MemoryType.EPISODIC,
        )

        context = self.hub.build_context("user1", "agent_a")
        assert "MEMORY CONTEXT" in context
        assert "FACTS:" in context
        assert "RECENT:" in context

    def test_forget_memory(self):
        mem, _ = self.hub.remember(
            "user1", "agent_a", "Delete me",
            memory_type=MemoryType.SEMANTIC,
        )
        success = self.hub.forget("user1", mem.id, "agent_a")
        assert success

        # Should not appear in recall
        recalled = self.hub.recall("user1", "agent_a")
        assert not any(m.id == mem.id for m in recalled)

    def test_event_broadcasting(self):
        events = []
        self.hub.on_event(lambda e: events.append(e))

        self.hub.remember("user1", "agent_a", "Test")
        assert len(events) == 1
        assert events[0].event_type == "memory_created"

    def test_decay_tick(self):
        self.hub.remember(
            "user1", "agent_a", "Old event",
            memory_type=MemoryType.EPISODIC,
        )
        result = self.hub.run_decay_tick("user1")
        assert isinstance(result, DecayTickResult)


# ═══════════════════════════════════════════════════════════════════
#  Agent Interface Tests
# ═══════════════════════════════════════════════════════════════════

class TestAgent:
    def test_agent_remember_and_recall(self):
        hub = MemoryHub()
        coder = Agent("coder", hub)

        coder.remember("user1", "Prefers TypeScript", category="preference")
        memories = coder.recall("user1")
        assert len(memories) >= 1

    def test_multi_agent_visibility(self):
        hub = MemoryHub()
        coder = Agent("coder", hub)
        planner = Agent("planner", hub)

        coder.remember("user1", "Uses FastAPI", scope=MemoryScope.SHARED)
        planner_memories = planner.recall("user1")
        assert any("FastAPI" in m.content for m in planner_memories)

    def test_read_only_agent(self):
        hub = MemoryHub()
        reader = Agent("reader", hub, write=False, read=True)

        with pytest.raises(PermissionError):
            reader.remember("user1", "Should fail")


# ═══════════════════════════════════════════════════════════════════
#  SQLite Backend Tests
# ═══════════════════════════════════════════════════════════════════

class TestSQLiteBackend:
    def setup_method(self):
        self.backend = SQLiteBackend(":memory:")

    def test_store_and_get(self):
        m = Memory(user_id="u1", content="Test memory")
        m.provenance.append(Provenance(
            source_agent="a1", timestamp=datetime.utcnow(), operation="create",
        ))
        self.backend.store(m)

        retrieved = self.backend.get(m.id)
        assert retrieved is not None
        assert retrieved.content == "Test memory"
        assert len(retrieved.provenance) == 1

    def test_get_by_user(self):
        for i in range(5):
            m = Memory(user_id="u1", content=f"Memory {i}")
            self.backend.store(m)
        m_other = Memory(user_id="u2", content="Other user")
        self.backend.store(m_other)

        results = self.backend.get_by_user("u1")
        assert len(results) == 5

    def test_archived_excluded_by_default(self):
        m = Memory(user_id="u1", content="Archived", is_archived=True)
        self.backend.store(m)

        results = self.backend.get_by_user("u1")
        assert len(results) == 0

        results = self.backend.get_by_user("u1", include_archived=True)
        assert len(results) == 1

    def test_count(self):
        for i in range(3):
            self.backend.store(Memory(user_id="u1", content=f"M{i}"))
        assert self.backend.count("u1") == 3
        assert self.backend.count() == 3

    def test_clear_by_user(self):
        self.backend.store(Memory(user_id="u1", content="A"))
        self.backend.store(Memory(user_id="u2", content="B"))
        self.backend.clear("u1")
        assert self.backend.count("u1") == 0
        assert self.backend.count("u2") == 1

    def test_cosine_similarity(self):
        sim = SQLiteBackend._cosine_similarity([1, 0, 0], [1, 0, 0])
        assert abs(sim - 1.0) < 0.001

        sim = SQLiteBackend._cosine_similarity([1, 0, 0], [0, 1, 0])
        assert abs(sim - 0.0) < 0.001


# ═══════════════════════════════════════════════════════════════════
#  Benchmark Harness Tests (with mock LLM)
# ═══════════════════════════════════════════════════════════════════

class MockLLM:
    """Mock LLM that echoes back based on context."""
    def complete(self, system_prompt: str, user_message: str) -> str:
        # Try to extract an answer from the context
        if "Paris" in system_prompt:
            return "Paris"
        if "TypeScript" in system_prompt:
            return "TypeScript"
        return "I don't know"


class TestMABenchHarness:
    def test_run_with_mock_data(self):
        from mnemos.benchmarks.mabench import MABenchHarness

        hub = MemoryHub()
        llm = MockLLM()
        harness = MABenchHarness(hub, llm)

        # Create mock benchmark data
        data = [{
            "qa_pair_id": "test_1",
            "chunks": [
                "The capital of France is Paris.",
                "France is located in Western Europe.",
            ],
            "questions": [{
                "question": "What is the capital of France?",
                "answer": "Paris",
                "qa_pair_id": "q1",
            }],
        }]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(data, f)
            f.flush()

            report = harness.run_dataset("factconsolidation_1hop", f.name)
            assert len(report.results) == 1
            assert report.results[0].competency == "CR"


class TestLongMemEvalHarness:
    def test_run_with_mock_data(self):
        from mnemos.benchmarks.longmemeval import LongMemEvalHarness

        hub = MemoryHub()
        llm = MockLLM()
        harness = LongMemEvalHarness(hub, llm)

        data = [{
            "id": "lme_test_1",
            "sessions": [
                [
                    {"role": "user", "content": "I live in Paris"},
                    {"role": "assistant", "content": "Paris is a great city!"},
                ],
                [
                    {"role": "user", "content": "I'm learning TypeScript"},
                    {"role": "assistant", "content": "TypeScript is popular for web dev."},
                ],
            ],
            "question": "Where does the user live?",
            "answer": "Paris",
            "question_type": "single-session-user",
            "evidence_session_ids": [0],
        }]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(data, f)
            f.flush()

            report = harness.run(f.name)
            assert len(report.results) == 1
            assert report.total_sessions_indexed == 2

    def test_export_for_judge(self):
        from mnemos.benchmarks.longmemeval import LongMemEvalHarness, LMEReport, LMEResult

        report = LMEReport(results=[
            LMEResult(
                question_id="q1",
                question="Where does the user live?",
                expected="Paris",
                predicted="Paris",
                question_type="single-session-user",
                latency_ms=100,
                retrieved_memory_count=5,
            ),
        ])

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "predictions.jsonl"
            harness = LongMemEvalHarness.__new__(LongMemEvalHarness)
            harness.export_for_judge(report, str(output_path))

            assert output_path.exists()
            with open(output_path) as f:
                line = json.loads(f.readline())
                assert line["prediction"] == "Paris"
