"""
LongMemEval evaluation harness.

Adapts Mnemos to the LongMemEval protocol (Wu et al., ICLR 2025):

    Three-stage memory pipeline:
        1. Indexing: Process chat sessions into memory store
        2. Retrieval: Find relevant memories for a question
        3. Reading: LLM generates answer from retrieved context

Five core abilities tested:
    IE  = Information Extraction (recall facts from sessions)
    MR  = Multi-Session Reasoning (synthesize across sessions)
    KU  = Knowledge Updates (track changing user info — our strength)
    TR  = Temporal Reasoning (use timestamps and time references)
    ABS = Abstention (refuse unanswerable questions)

Evaluation uses GPT-4o judge (>97% agreement with humans).

Usage:
    harness = LongMemEvalHarness(hub, llm)
    results = harness.run("path/to/longmemeval_s_cleaned.json")
    harness.print_report(results)
    harness.export_for_judge(results, "outputs/predictions.json")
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
    """Interface for the LLM used during evaluation."""
    def complete(self, system_prompt: str, user_message: str) -> str: ...


@dataclass
class LMEQuestion:
    """A single LongMemEval question instance."""
    question_id: str
    question: str
    answer: str
    question_type: str          # IE, MR, KU, TR, ABS (or subtypes)
    evidence_session_ids: list[int] = field(default_factory=list)
    timestamp: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class LMEResult:
    """Result for a single question."""
    question_id: str
    question: str
    expected: str
    predicted: str
    question_type: str
    latency_ms: float
    retrieved_memory_count: int
    retrieved_session_ids: list[int] = field(default_factory=list)
    # Retrieval metrics (if evidence labels available)
    recall_at_k: Optional[float] = None
    ndcg_at_k: Optional[float] = None


@dataclass
class LMEReport:
    """Aggregated LongMemEval results."""
    results: list[LMEResult] = field(default_factory=list)
    total_time_s: float = 0.0
    total_sessions_indexed: int = 0

    def accuracy_by_type(self) -> dict[str, dict[str, Any]]:
        """Group metrics by question type."""
        by_type: dict[str, list[LMEResult]] = {}
        for r in self.results:
            qtype = self._normalize_type(r.question_type)
            by_type.setdefault(qtype, []).append(r)

        report = {}
        for qtype, results in by_type.items():
            recalls = [r.recall_at_k for r in results if r.recall_at_k is not None]
            report[qtype] = {
                "count": len(results),
                "avg_latency_ms": sum(r.latency_ms for r in results) / len(results),
                "avg_memories_retrieved": sum(r.retrieved_memory_count for r in results) / len(results),
                "avg_recall_at_k": sum(recalls) / len(recalls) if recalls else None,
            }
        return report

    @staticmethod
    def _normalize_type(qtype: str) -> str:
        """Normalize question types to the 5 core abilities."""
        type_map = {
            "single-session-user": "IE",
            "single-session-assistant": "IE",
            "multi-session": "MR",
            "knowledge-update": "KU",
            "temporal-reasoning": "TR",
            "unanswerable": "ABS",
        }
        return type_map.get(qtype, qtype.upper()[:3])

    def to_dict(self) -> dict:
        return {
            "total_questions": len(self.results),
            "total_sessions_indexed": self.total_sessions_indexed,
            "total_time_s": self.total_time_s,
            "by_type": self.accuracy_by_type(),
        }


class LongMemEvalHarness:
    """
    Evaluation harness for LongMemEval.

    Implements the three-stage memory pipeline protocol:
        1. INDEXING: Sessions fed one-by-one → Mnemos stores memories
        2. RETRIEVAL: Question triggers memory recall
        3. READING: LLM answers from recalled context
    """

    def __init__(
        self,
        hub: MemoryHub,
        llm: LLMBackend,
        agent_id: str = "mnemos_lme_agent",
        token_budget: int = 2000,
        retrieval_top_k: int = 20,
    ):
        self.hub = hub
        self.llm = llm
        self.agent_id = agent_id
        self.token_budget = token_budget
        self.top_k = retrieval_top_k

        self.hub.register_agent(agent_id, can_write=True, can_read=True)

    def run(
        self,
        data_path: str,
        limit: Optional[int] = None,
    ) -> LMEReport:
        """
        Run the full LongMemEval evaluation.

        The data file contains question instances, each with a chat history
        of sessions. We index all sessions, then answer all questions.
        """
        data = self._load_data(data_path)
        report = LMEReport()
        start_time = time.time()

        for idx, item in enumerate(data):
            if limit and len(report.results) >= limit:
                break

            user_id = f"lme_{item.get('id', idx)}"
            self.hub.clear(user_id)

            # Stage 1: Index all sessions
            sessions = item.get("sessions", item.get("history", []))
            for si, session in enumerate(sessions):
                self._index_session(user_id, session, session_index=si)
                report.total_sessions_indexed += 1

            # Run decay tick to let promotion logic work
            self.hub.run_decay_tick(user_id)

            # Stage 2 + 3: Retrieve and answer
            question = item.get("question", "")
            answer = item.get("answer", "")
            qtype = item.get("question_type", item.get("type", "unknown"))
            evidence_ids = item.get("evidence_session_ids", [])

            result = self._evaluate_question(
                user_id=user_id,
                question=question,
                expected=answer,
                question_id=item.get("id", str(idx)),
                question_type=qtype,
                evidence_session_ids=evidence_ids,
            )
            report.results.append(result)

        report.total_time_s = time.time() - start_time
        return report

    def _index_session(
        self,
        user_id: str,
        session: Any,
        session_index: int = 0,
    ) -> None:
        """
        Index a single chat session into Mnemos.

        Sessions can be:
            - A list of turns [{"role": "user", "content": "..."}, ...]
            - A string (raw session text)
            - A dict with "turns" or "messages" key

        Strategy:
            - Each round (user + assistant turn pair) → episodic memory
            - Extract any factual statements → semantic memory
            - Tag with session index for retrieval metrics
        """
        turns = self._extract_turns(session)

        # Process each round (user turn + assistant response)
        for i in range(0, len(turns), 2):
            user_turn = turns[i] if i < len(turns) else ""
            assistant_turn = turns[i + 1] if i + 1 < len(turns) else ""

            # Store the full round as episodic memory
            round_text = f"User: {user_turn}\nAssistant: {assistant_turn}"
            self.hub.remember(
                user_id=user_id,
                agent_id=self.agent_id,
                content=round_text,
                memory_type=MemoryType.EPISODIC,
                scope=MemoryScope.SHARED,
                tags=[f"session_{session_index}", f"round_{i // 2}"],
                relevance_score=0.8,
                metadata={"session_index": session_index, "round_index": i // 2},
            )

            # Extract factual content for semantic storage
            for turn_text in [user_turn, assistant_turn]:
                if turn_text and self._contains_factual_content(turn_text):
                    self.hub.remember(
                        user_id=user_id,
                        agent_id=self.agent_id,
                        content=turn_text,
                        memory_type=MemoryType.SEMANTIC,
                        scope=MemoryScope.SHARED,
                        category="fact",
                        tags=[f"session_{session_index}"],
                        relevance_score=0.9,
                        metadata={"session_index": session_index},
                    )

    def _evaluate_question(
        self,
        user_id: str,
        question: str,
        expected: str,
        question_id: str,
        question_type: str,
        evidence_session_ids: list[int],
    ) -> LMEResult:
        """Evaluate a single question through the retrieval + reading pipeline."""
        start = time.time()

        # Stage 2: Retrieval
        memories = self.hub.recall(user_id, self.agent_id, self.token_budget)
        context = self.hub.build_context(user_id, self.agent_id, self.token_budget)

        # Stage 3: Reading (LLM answers)
        system_prompt = f"""You are a helpful assistant answering questions about
past conversations. Use the memory context below to answer accurately.
If the information is not available in your memory, say "I don't have that information."

{context}"""

        predicted = self.llm.complete(system_prompt, question)
        latency = (time.time() - start) * 1000

        # Compute retrieval metrics if evidence labels are available
        retrieved_sessions = self._get_retrieved_session_ids(memories)
        recall_at_k = None
        if evidence_session_ids:
            recall_at_k = self._compute_recall(
                retrieved=retrieved_sessions,
                gold=evidence_session_ids,
            )

        return LMEResult(
            question_id=question_id,
            question=question,
            expected=expected,
            predicted=predicted,
            question_type=question_type,
            latency_ms=latency,
            retrieved_memory_count=len(memories),
            retrieved_session_ids=retrieved_sessions,
            recall_at_k=recall_at_k,
        )

    def _get_retrieved_session_ids(self, memories: list[Memory]) -> list[int]:
        """Extract session IDs from retrieved memories."""
        session_ids = set()
        for m in memories:
            sid = m.metadata.get("session_index")
            if sid is not None:
                session_ids.add(sid)
        return sorted(session_ids)

    def _compute_recall(
        self,
        retrieved: list[int],
        gold: list[int],
    ) -> float:
        """Compute Recall@k: fraction of gold sessions retrieved."""
        if not gold:
            return 1.0  # No evidence needed
        retrieved_set = set(retrieved)
        hits = sum(1 for g in gold if g in retrieved_set)
        return hits / len(gold)

    def _extract_turns(self, session: Any) -> list[str]:
        """Extract turn texts from various session formats."""
        if isinstance(session, str):
            # Raw text — split on "User:" / "Assistant:" markers
            lines = session.split("\n")
            return [line.strip() for line in lines if line.strip()]

        if isinstance(session, list):
            if all(isinstance(t, str) for t in session):
                return session
            if all(isinstance(t, dict) for t in session):
                return [
                    t.get("content", t.get("text", str(t)))
                    for t in session
                ]

        if isinstance(session, dict):
            for key in ["turns", "messages", "rounds", "dialogue"]:
                if key in session:
                    return self._extract_turns(session[key])
            # Fallback: use the whole dict as a single turn
            return [json.dumps(session)]

        return [str(session)]

    def _contains_factual_content(self, text: str) -> bool:
        """Heuristic: does this text contain extractable facts?"""
        indicators = [
            " is ", " am ", " are ", " was ", " were ",
            " my ", " i'm ", " i am ", " i have ",
            " prefers ", " likes ", " uses ", " works at ",
            " lives in ", " born ", " started ", " changed ",
            " email ", " phone ", " address ", " birthday ",
        ]
        text_lower = text.lower()
        return any(ind in text_lower for ind in indicators)

    def export_for_judge(
        self,
        report: LMEReport,
        output_path: str,
    ) -> None:
        """
        Export predictions in the format expected by LongMemEval's
        evaluate_qa.py script (GPT-4o judge).

        Each line: {"id": ..., "question": ..., "prediction": ..., "answer": ...}
        """
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)

        with open(p, "w") as f:
            for r in report.results:
                line = json.dumps({
                    "id": r.question_id,
                    "question": r.question,
                    "prediction": r.predicted,
                    "answer": r.expected,
                    "question_type": r.question_type,
                })
                f.write(line + "\n")

        print(f"Exported {len(report.results)} predictions to {output_path}")
        print(f"Run evaluation: python evaluate_qa.py gpt-4o {output_path} oracle.json")

    def _load_data(self, path: str) -> list[dict]:
        """Load LongMemEval data (JSON or JSONL)."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Data not found: {path}")

        if p.suffix == ".jsonl":
            with open(p) as f:
                return [json.loads(line) for line in f if line.strip()]

        with open(p) as f:
            data = json.load(f)

        if isinstance(data, list):
            return data
        return [data]

    @staticmethod
    def print_report(report: LMEReport) -> None:
        """Print a formatted LongMemEval report."""
        print("\n" + "=" * 60)
        print("  LONGMEMEVAL EVALUATION REPORT")
        print("=" * 60)
        print(f"\n  Total questions:      {len(report.results)}")
        print(f"  Sessions indexed:     {report.total_sessions_indexed}")
        print(f"  Total time:           {report.total_time_s:.1f}s")

        by_type = report.accuracy_by_type()
        if by_type:
            print("\n  By ability:")
            labels = {
                "IE": "Information Extraction",
                "MR": "Multi-Session Reasoning",
                "KU": "Knowledge Updates",
                "TR": "Temporal Reasoning",
                "ABS": "Abstention",
            }
            for qtype, metrics in sorted(by_type.items()):
                label = labels.get(qtype, qtype)
                recall = metrics.get("avg_recall_at_k")
                recall_str = f"  Recall@k: {recall:.2f}" if recall is not None else ""
                print(
                    f"    {label:30s} "
                    f"n={metrics['count']:3d}  "
                    f"latency={metrics['avg_latency_ms']:.0f}ms  "
                    f"memories={metrics['avg_memories_retrieved']:.0f}"
                    f"{recall_str}"
                )

        print("\n" + "=" * 60)
