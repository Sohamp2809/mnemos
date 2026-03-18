"""
MemoryAgentBench evaluation harness.

Adapts Mnemos to the MemoryAgentBench protocol (Hu et al., ICLR 2026):

    Phase 1 — Memory construction:
        Chunks are fed incrementally, simulating multi-turn interaction.
        Mnemos processes each chunk through the extractor → decay engine
        → conflict detector pipeline.

    Phase 2 — Query execution:
        Questions are posed. Mnemos recalls context and the LLM answers
        using injected memory.

Four competencies tested:
    AR  = Accurate Retrieval (needle-in-haystack across chunks)
    TTL = Test-Time Learning (in-context skill acquisition)
    LRU = Long-Range Understanding (global comprehension of 100K+ tokens)
    CR  = Conflict Resolution (handle contradictory facts — our strength)

Usage:
    harness = MABenchHarness(hub, llm_provider)
    results = harness.run_dataset("factconsolidation", data_path="path/to/data.json")
    harness.print_report(results)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Protocol, runtime_checkable

from mnemos.core.hub import MemoryHub
from mnemos.core.memory import Memory, MemoryType, MemoryScope


@runtime_checkable
class LLMBackend(Protocol):
    """Interface for the LLM used to answer benchmark questions."""
    def complete(self, system_prompt: str, user_message: str) -> str: ...


@dataclass
class BenchmarkQuestion:
    """A single evaluation question from the benchmark."""
    qa_pair_id: str
    question: str
    expected_answer: str
    competency: str         # AR, TTL, LRU, CR
    dataset: str            # ruler, eventqa, factconsolidation, etc.
    metadata: dict = field(default_factory=dict)


@dataclass
class BenchmarkResult:
    """Result for a single question."""
    qa_pair_id: str
    question: str
    expected: str
    predicted: str
    competency: str
    dataset: str
    correct: bool
    latency_ms: float
    memory_count: int       # How many memories were in context
    token_estimate: int     # Estimated tokens used for memory context


@dataclass
class BenchmarkReport:
    """Aggregated results across all questions."""
    results: list[BenchmarkResult] = field(default_factory=list)
    total_time_s: float = 0.0

    @property
    def accuracy(self) -> float:
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.correct) / len(self.results)

    def accuracy_by_competency(self) -> dict[str, float]:
        by_comp: dict[str, list[bool]] = {}
        for r in self.results:
            by_comp.setdefault(r.competency, []).append(r.correct)
        return {k: sum(v) / len(v) for k, v in by_comp.items()}

    def accuracy_by_dataset(self) -> dict[str, float]:
        by_ds: dict[str, list[bool]] = {}
        for r in self.results:
            by_ds.setdefault(r.dataset, []).append(r.correct)
        return {k: sum(v) / len(v) for k, v in by_ds.items()}

    @property
    def avg_latency_ms(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.latency_ms for r in self.results) / len(self.results)

    @property
    def avg_memory_tokens(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.token_estimate for r in self.results) / len(self.results)

    def to_dict(self) -> dict:
        return {
            "overall_accuracy": self.accuracy,
            "by_competency": self.accuracy_by_competency(),
            "by_dataset": self.accuracy_by_dataset(),
            "avg_latency_ms": self.avg_latency_ms,
            "avg_memory_tokens": self.avg_memory_tokens,
            "total_questions": len(self.results),
            "total_time_s": self.total_time_s,
        }


class MABenchHarness:
    """
    Evaluation harness for MemoryAgentBench.

    Implements the two-phase protocol:
        1. Feed chunks incrementally → build memory
        2. Answer questions using recalled memory context
    """

    # Map dataset names to competencies
    DATASET_COMPETENCY = {
        "ruler_niah_mk": "AR",
        "ruler_niah_mv": "AR",
        "ruler_niah_mq": "AR",
        "eventqa": "AR",
        "ruler_cwe": "TTL",
        "ruler_fwe": "TTL",
        "infbench_qa": "LRU",
        "infbench_sum": "LRU",
        "longmemeval": "LRU",
        "factconsolidation_1hop": "CR",
        "factconsolidation_2hop": "CR",
        "factconsolidation_3hop": "CR",
    }

    def __init__(
        self,
        hub: MemoryHub,
        llm: LLMBackend,
        agent_id: str = "mnemos_bench_agent",
        chunk_size: int = 512,
        token_budget: int = 800,
    ):
        self.hub = hub
        self.llm = llm
        self.agent_id = agent_id
        self.chunk_size = chunk_size
        self.token_budget = token_budget

        # Register benchmark agent
        self.hub.register_agent(agent_id, can_write=True, can_read=True)

    def run_dataset(
        self,
        dataset_name: str,
        data_path: str,
        limit: Optional[int] = None,
    ) -> BenchmarkReport:
        """
        Run a full benchmark evaluation on a dataset.

        Args:
            dataset_name: Name matching DATASET_COMPETENCY keys
            data_path: Path to the JSON data file
            limit: Max number of questions to evaluate (for quick testing)
        """
        data = self._load_data(data_path)
        competency = self.DATASET_COMPETENCY.get(dataset_name, "UNKNOWN")

        report = BenchmarkReport()
        start_time = time.time()

        for item in data:
            # Phase 1: Memory construction
            user_id = f"bench_{item.get('qa_pair_id', 'unknown')}"
            self.hub.clear(user_id)

            chunks = item.get("chunks", [])
            if not chunks and "context" in item:
                # Split context into chunks if not pre-chunked
                context = item["context"]
                chunks = self._split_into_chunks(context)

            for i, chunk in enumerate(chunks):
                self._ingest_chunk(user_id, chunk, session_index=i)

            # Phase 2: Query execution
            questions = item.get("questions", [])
            if not questions and "question" in item:
                questions = [{
                    "question": item["question"],
                    "answer": item.get("answer", item.get("expected_answer", "")),
                    "qa_pair_id": item.get("qa_pair_id", ""),
                }]

            for q in questions:
                if limit and len(report.results) >= limit:
                    break

                result = self._evaluate_question(
                    user_id=user_id,
                    question=q["question"],
                    expected=q.get("answer", ""),
                    qa_pair_id=q.get("qa_pair_id", ""),
                    competency=competency,
                    dataset=dataset_name,
                )
                report.results.append(result)

            if limit and len(report.results) >= limit:
                break

        report.total_time_s = time.time() - start_time
        return report

    def _ingest_chunk(self, user_id: str, chunk: str, session_index: int = 0) -> None:
        """
        Process a single chunk through the Mnemos pipeline.

        This simulates what happens in production:
            1. Extract facts from the chunk
            2. Store as episodic memory (session event)
            3. If patterns emerge, the decay engine promotes to semantic
        """
        # Store the chunk content as an episodic memory
        self.hub.remember(
            user_id=user_id,
            agent_id=self.agent_id,
            content=chunk,
            memory_type=MemoryType.EPISODIC,
            scope=MemoryScope.SHARED,
            tags=[f"session_{session_index}", "chunk"],
            relevance_score=0.8,
        )

        # For conflict resolution benchmarks: also extract any factual
        # statements and store as semantic memories
        if self._looks_like_fact(chunk):
            self.hub.remember(
                user_id=user_id,
                agent_id=self.agent_id,
                content=chunk,
                memory_type=MemoryType.SEMANTIC,
                scope=MemoryScope.SHARED,
                category="fact",
                tags=["extracted"],
                relevance_score=0.9,
            )

    def _evaluate_question(
        self,
        user_id: str,
        question: str,
        expected: str,
        qa_pair_id: str,
        competency: str,
        dataset: str,
    ) -> BenchmarkResult:
        """Evaluate a single question using recalled memory context."""
        start = time.time()

        # Recall context
        context = self.hub.build_context(
            user_id, self.agent_id, token_budget=self.token_budget,
        )
        memories = self.hub.recall(user_id, self.agent_id, self.token_budget)

        # Build prompt and get answer
        system_prompt = f"""You are answering a question based on information you've been given.
Use the memory context below to answer accurately and concisely.

{context}"""

        predicted = self.llm.complete(system_prompt, question)
        latency = (time.time() - start) * 1000

        # Simple correctness check (benchmark uses GPT-4o judge in production)
        correct = self._check_answer(predicted, expected)

        token_est = sum(len(m.content.split()) for m in memories) * 1.3

        return BenchmarkResult(
            qa_pair_id=qa_pair_id,
            question=question,
            expected=expected,
            predicted=predicted,
            competency=competency,
            dataset=dataset,
            correct=correct,
            latency_ms=latency,
            memory_count=len(memories),
            token_estimate=int(token_est),
        )

    def _check_answer(self, predicted: str, expected: str) -> bool:
        """
        Basic answer checking. In production, use GPT-4o as judge
        (matching MemoryAgentBench's eval protocol).

        This heuristic is for local development iteration.
        """
        pred_lower = predicted.lower().strip()
        exp_lower = expected.lower().strip()

        # Exact match
        if exp_lower in pred_lower:
            return True

        # Word overlap check (lenient)
        exp_words = set(exp_lower.split())
        pred_words = set(pred_lower.split())
        if exp_words and pred_words:
            overlap = len(exp_words & pred_words) / len(exp_words)
            if overlap >= 0.6:
                return True

        return False

    def _looks_like_fact(self, chunk: str) -> bool:
        """Heuristic: does this chunk contain factual statements?"""
        fact_indicators = [
            " is ", " are ", " was ", " were ",
            " prefers ", " uses ", " works ",
            " changed ", " moved ", " switched ",
            " updated ", " corrected ",
        ]
        chunk_lower = chunk.lower()
        return any(ind in chunk_lower for ind in fact_indicators)

    def _split_into_chunks(self, text: str, chunk_size: int = 512) -> list[str]:
        """Split text into chunks of approximately chunk_size tokens."""
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size):
            chunk = " ".join(words[i:i + chunk_size])
            chunks.append(chunk)
        return chunks

    def _load_data(self, path: str) -> list[dict]:
        """Load benchmark data from JSON file."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Benchmark data not found: {path}")

        with open(p) as f:
            data = json.load(f)

        if isinstance(data, dict):
            # Some datasets wrap in a top-level key
            for key in ["data", "examples", "items", "questions"]:
                if key in data:
                    return data[key]
            return [data]

        return data

    @staticmethod
    def print_report(report: BenchmarkReport) -> None:
        """Print a formatted benchmark report."""
        print("\n" + "=" * 60)
        print("  MEMORYAGENTBENCH EVALUATION REPORT")
        print("=" * 60)
        print(f"\n  Overall accuracy: {report.accuracy:.1%}")
        print(f"  Total questions:  {len(report.results)}")
        print(f"  Total time:       {report.total_time_s:.1f}s")
        print(f"  Avg latency:      {report.avg_latency_ms:.0f}ms")
        print(f"  Avg memory tokens: {report.avg_memory_tokens:.0f}")

        by_comp = report.accuracy_by_competency()
        if by_comp:
            print("\n  By competency:")
            for comp, acc in sorted(by_comp.items()):
                label = {
                    "AR": "Accurate Retrieval",
                    "TTL": "Test-Time Learning",
                    "LRU": "Long-Range Understanding",
                    "CR": "Conflict Resolution",
                }.get(comp, comp)
                print(f"    {label:30s} {acc:.1%}")

        by_ds = report.accuracy_by_dataset()
        if by_ds:
            print("\n  By dataset:")
            for ds, acc in sorted(by_ds.items()):
                print(f"    {ds:30s} {acc:.1%}")

        print("\n" + "=" * 60)
