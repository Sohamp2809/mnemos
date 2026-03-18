"""
Conflict detector — finds contradictions between memories.

Three-stage detection pipeline:
    1. Candidate selection: embedding similarity OR heuristic to find related pairs
    2. Contradiction verification: confirm the pair actually conflicts (not just related)
    3. Conflict classification: determine the type → drives resolution strategy

Built-in embedding support via sentence-transformers (optional dependency).
Falls back to heuristic detection when no embeddings available.

Benchmark targets:
    - MemoryAgentBench CR: FactConsolidation 1/2/3-hop contradictions
    - LongMemEval KU: Knowledge updates across sessions
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional, Protocol, runtime_checkable

from mnemos.core.memory import Memory, ConflictType


# ─── Provider Interfaces ─────────────────────────────────────────


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Interface for any embedding model."""
    def embed(self, text: str) -> list[float]: ...
    def similarity(self, a: list[float], b: list[float]) -> float: ...


@runtime_checkable
class LLMProvider(Protocol):
    """Interface for LLM-based conflict classification."""
    def classify_conflict(self, memory_a: str, memory_b: str) -> ConflictType: ...


# ─── Built-in Embedding Provider ─────────────────────────────────


@lru_cache(maxsize=4)
def _load_sentence_transformer(model_name: str):
    """Lazily load and cache the sentence-transformers model."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


class SentenceTransformerEmbeddingProvider:
    """
    Real embedding provider backed by sentence-transformers.

    Default model: all-MiniLM-L6-v2
    Install: pip install sentence-transformers
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name

    def embed(self, text: str) -> list[float]:
        model = _load_sentence_transformer(self.model_name)
        vector = model.encode(text or "", normalize_embeddings=True)
        if hasattr(vector, "tolist"):
            return vector.tolist()
        return [float(x) for x in vector]

    def similarity(self, a: list[float], b: list[float]) -> float:
        """Cosine similarity via dot product (embeddings are normalized)."""
        if not a or not b:
            return 0.0
        score = sum(float(x) * float(y) for x, y in zip(a, b))
        return max(-1.0, min(1.0, float(score)))


# ─── Configuration ───────────────────────────────────────────────


@dataclass
class DetectorConfig:
    """
    Tunable thresholds — calibrate against benchmark dev sets.

    Usage:
        config = DetectorConfig(similarity_threshold=0.60)
        detector = ConflictDetector(config=config)
    """
    similarity_threshold: float = 0.70
    contradiction_threshold: float = 0.50    # Minimum confidence to flag
    max_candidates_per_memory: int = 10      # Cap to prevent O(n) LLM calls
    enable_multi_hop: bool = True
    multi_hop_similarity: float = 0.60


# ─── Detection Output ────────────────────────────────────────────


@dataclass
class ConflictCandidate:
    """
    A pair of memories identified as conflicting.

    confidence + reasoning enable the resolver to handle borderline
    cases and benchmarks to report confidence-weighted metrics.
    """
    new_memory: Memory
    existing_memory: Memory
    similarity_score: float
    conflict_type: ConflictType = ConflictType.NO_CONFLICT
    confidence: float = 0.0
    reasoning: str = ""
    hop_chain: list[str] = field(default_factory=list)


# ─── The Detector ────────────────────────────────────────────────


class ConflictDetector:
    """
    Detects contradictions between new and existing memories.

    Pipeline:
        1. CANDIDATE SELECTION — embedding or heuristic similarity
        2. TOPIC VERIFICATION  — confirm they discuss the same subject
        3. CONTRADICTION CHECK  — explicit evidence required to flag
        4. CLASSIFICATION       — determine type for resolution strategy
        5. MULTI-HOP (optional) — transitive contradiction chains

    Without providers, uses heuristic fallbacks.
    With providers, uses embeddings for stage 1 and LLM for stages 2-4.
    """

    STOPWORDS = frozenset({
        "a", "an", "the", "is", "are", "am", "was", "were",
        "be", "been", "being", "to", "of", "in", "on", "at",
        "for", "from", "with", "by", "about", "as", "it",
        "this", "that", "these", "those", "and", "or", "but",
        "if", "then", "than", "so", "because", "while", "into",
        "my", "your", "his", "her", "their", "our", "i", "you",
        "he", "she", "they", "we", "me", "him", "them", "us",
        "do", "does", "did", "doing", "have", "has", "had",
        "having", "can", "could", "should", "would", "will",
        "just", "very", "really", "also", "been", "user",
    })

    OPPOSITE_PAIRS = [
        ("online", "offline"), ("enabled", "disabled"),
        ("enable", "disable"), ("active", "inactive"),
        ("open", "closed"), ("public", "private"),
        ("present", "absent"), ("true", "false"),
        ("yes", "no"), ("allow", "deny"),
        ("allowed", "denied"), ("running", "stopped"),
        ("started", "stopped"), ("success", "failure"),
        ("succeeded", "failed"), ("like", "dislike"),
        ("likes", "dislikes"), ("love", "hate"),
        ("accept", "reject"), ("accepted", "rejected"),
        ("increase", "decrease"), ("increased", "decreased"),
        ("include", "exclude"), ("included", "excluded"),
    ]

    # Compiled once — word-boundary-safe negation detection
    _NEGATION_PATTERN = re.compile(
        r"""\b(
            not | never | no | none | cannot | can't |
            don't | doesn't | didn't | isn't | aren't |
            wasn't | weren't | won't | shouldn't | wouldn't |
            couldn't | no\s+longer | stopped
        )\b""",
        re.IGNORECASE | re.VERBOSE,
    )

    # Transition verbs that signal a factual change
    _TRANSITION_PATTERN = re.compile(
        r"""\b(
            switched\s+to | moved\s+to | changed\s+to | migrated\s+to |
            transitioned\s+to | replaced\s+with | upgraded\s+to |
            downgraded\s+to | converted\s+to | relocated |
            no\s+longer\s+uses | stopped\s+using | quit | resigned\s+from |
            moved\s+from | migrated\s+from | now\s+uses | now\s+prefers |
            used\s+to | instead\s+of
        )\b""",
        re.IGNORECASE | re.VERBOSE,
    )

    def __init__(
        self,
        embedding_provider: Optional[EmbeddingProvider] = None,
        llm_provider: Optional[LLMProvider] = None,
        config: Optional[DetectorConfig] = None,
        # Legacy: accept similarity_threshold directly
        similarity_threshold: Optional[float] = None,
    ):
        self.embedding_provider = embedding_provider
        self.llm_provider = llm_provider

        if config is not None:
            self.config = config
        else:
            self.config = DetectorConfig()
        # Legacy parameter override
        if similarity_threshold is not None:
            self.config.similarity_threshold = similarity_threshold

    # ─── Public API ──────────────────────────────────────────────

    def detect(
        self,
        new_memory: Memory,
        existing_memories: list[Memory],
    ) -> list[ConflictCandidate]:
        """
        Find all existing memories that conflict with a new memory.

        Only semantic memories are checked — episodic memories coexist.
        """
        if not new_memory.is_semantic:
            return []

        semantic_existing = [
            m for m in existing_memories
            if m.is_semantic and m.is_active and m.id != new_memory.id
        ]
        if not semantic_existing:
            return []

        # Stage 1: Find similar candidates
        candidates = self._select_candidates(new_memory, semantic_existing)

        # Stages 2-4: Verify + classify each candidate
        verified = []
        for existing, sim_score in candidates:
            result = self._verify_and_classify(new_memory, existing, sim_score)
            if result is not None:
                verified.append(result)

        # Stage 5: Multi-hop transitive detection (if no direct conflicts found)
        if self.config.enable_multi_hop and not verified:
            hop_results = self._detect_multi_hop(new_memory, semantic_existing)
            verified.extend(hop_results)

        # Sort by confidence descending
        verified.sort(key=lambda c: c.confidence, reverse=True)
        return verified

    # ─── Stage 1: Candidate Selection ────────────────────────────

    def _select_candidates(
        self,
        new_memory: Memory,
        existing: list[Memory],
    ) -> list[tuple[Memory, float]]:
        """Find related memories above similarity threshold, capped."""
        scored = []
        for mem in existing:
            sim = self._compute_similarity(new_memory, mem)
            if sim >= self.config.similarity_threshold:
                scored.append((mem, sim))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[: self.config.max_candidates_per_memory]

    def _compute_similarity(self, a: Memory, b: Memory) -> float:
        """
        Compute similarity — auto-embeds on demand if provider exists.
        Falls back to heuristic if no provider or embedding fails.
        """
        if self.embedding_provider:
            try:
                if not a.embedding:
                    a.embedding = self.embedding_provider.embed(
                        self._memory_text(a)
                    )
                if not b.embedding:
                    b.embedding = self.embedding_provider.embed(
                        self._memory_text(b)
                    )
                return self.embedding_provider.similarity(a.embedding, b.embedding)
            except Exception:
                pass

        return self._heuristic_similarity(a, b)

    def _heuristic_similarity(self, a: Memory, b: Memory) -> float:
        """
        Multi-signal heuristic similarity.
        Stopword-filtered tokens, tag overlap, category match.
        """
        score = 0.0
        weights_used = 0.0

        # Tag overlap (Jaccard)
        if a.tags and b.tags:
            a_tags = {t.strip().lower() for t in a.tags if t}
            b_tags = {t.strip().lower() for t in b.tags if t}
            union = a_tags | b_tags
            if union:
                score += (len(a_tags & b_tags) / len(union)) * 0.25
                weights_used += 0.25

        # Category match
        if a.category and b.category:
            if a.category == b.category:
                score += 0.20
            weights_used += 0.20

        # Content word overlap (stopwords removed)
        a_words = self._meaningful_tokens(a.content)
        b_words = self._meaningful_tokens(b.content)
        if a_words and b_words:
            union = a_words | b_words
            if union:
                score += (len(a_words & b_words) / len(union)) * 0.40
                weights_used += 0.40

        # Entity overlap (capitalized words as proxy for proper nouns)
        a_ents = self._extract_entities(a.content)
        b_ents = self._extract_entities(b.content)
        if a_ents and b_ents:
            ent_union = a_ents | b_ents
            if ent_union:
                score += (len(a_ents & b_ents) / len(ent_union)) * 0.15
                weights_used += 0.15

        # Normalize when not all signals available
        if 0 < weights_used < 1.0:
            score = score / weights_used

        return min(score, 1.0)

    # ─── Stages 2-4: Verify + Classify ───────────────────────────

    def _verify_and_classify(
        self,
        new: Memory,
        existing: Memory,
        similarity: float,
    ) -> Optional[ConflictCandidate]:
        """
        Gate: are these actually contradictory (not just related)?
        If yes, classify the conflict type.
        Returns None if no contradiction found.
        """
        if self.llm_provider:
            try:
                conflict_type = self.llm_provider.classify_conflict(
                    new.content, existing.content,
                )
                if conflict_type != ConflictType.NO_CONFLICT:
                    return ConflictCandidate(
                        new_memory=new,
                        existing_memory=existing,
                        similarity_score=similarity,
                        conflict_type=conflict_type,
                        confidence=0.90,
                        reasoning="LLM classification",
                    )
                return None
            except Exception:
                pass

        return self._heuristic_verify_and_classify(new, existing, similarity)

    def _heuristic_verify_and_classify(
        self,
        new: Memory,
        existing: Memory,
        similarity: float,
    ) -> Optional[ConflictCandidate]:
        """
        Rule-based verification + classification.

        KEY DESIGN: Default is NO_CONFLICT.
        Must pass explicit evidence to be flagged.
        """
        conflict_type = ConflictType.NO_CONFLICT
        confidence = 0.0
        reasoning = ""

        new_text = self._normalize(new.content)
        existing_text = self._normalize(existing.content)

        # ── Check 1: Context-dependent coexistence ────────────────
        if (
            new.context_scope
            and existing.context_scope
            and new.context_scope != existing.context_scope
        ):
            conflict_type = ConflictType.CONTEXT_DEPENDENT
            confidence = 0.85
            reasoning = f"Different scopes: '{new.context_scope}' vs '{existing.context_scope}'"

        # ── Check 2: Preference evolution ─────────────────────────
        elif new.category == "preference" and existing.category == "preference":
            if new_text != existing_text:
                conflict_type = ConflictType.PREFERENCE_EVOLUTION
                confidence = 0.80
                reasoning = "Same preference category, different content"

        # ── Below this point: verify same topic first ─────────────
        elif not self._same_topic_signal(new, existing):
            return None  # Not about the same thing → no conflict

        # ── Check 3: Explicit transition language ─────────────────
        elif self._has_transition_language(new_text):
            conflict_type = ConflictType.FACTUAL_CORRECTION
            confidence = 0.85
            reasoning = "Transition language detected in new memory"

        # ── Check 4: Opposite terms ───────────────────────────────
        elif self._has_explicit_opposition(new_text, existing_text):
            conflict_type = ConflictType.FACTUAL_CORRECTION
            confidence = 0.80
            reasoning = "Opposite terms detected"

        # ── Check 5: Negation mismatch ────────────────────────────
        elif self._has_negation_mismatch(new_text, existing_text):
            conflict_type = ConflictType.FACTUAL_CORRECTION
            confidence = 0.80
            reasoning = "Negation mismatch detected"

        # ── Check 6: Numeric value conflict ───────────────────────
        elif self._has_numeric_conflict(new_text, existing_text):
            conflict_type = ConflictType.FACTUAL_CORRECTION
            confidence = 0.70
            reasoning = "Different numeric values for same topic"

        # ── Check 7: Slot replacement (high overlap, key diff) ────
        elif self._has_slot_replacement(new_text, existing_text):
            conflict_type = ConflictType.FACTUAL_CORRECTION
            confidence = 0.65
            reasoning = "Same structure, different value"

        # ── DEFAULT: No conflict ──────────────────────────────────
        if conflict_type == ConflictType.NO_CONFLICT:
            return None

        if confidence < self.config.contradiction_threshold:
            return None

        return ConflictCandidate(
            new_memory=new,
            existing_memory=existing,
            similarity_score=similarity,
            conflict_type=conflict_type,
            confidence=confidence,
            reasoning=reasoning,
        )

    # ─── Stage 5: Multi-Hop Detection ────────────────────────────

    def _detect_multi_hop(
        self,
        new_memory: Memory,
        all_semantic: list[Memory],
    ) -> list[ConflictCandidate]:
        """
        Detect 2-hop transitive contradictions.

        Example (FactConsolidation 2-hop):
            M1: "David works at the downtown office"
            M2: "TechCorp closed the downtown office, moved to Riverside"
            New memory contradicts M1 through M2's update.
        """
        if not self.config.enable_multi_hop:
            return []

        results = []
        threshold = self.config.multi_hop_similarity

        for intermediate in all_semantic:
            sim_new_mid = self._compute_similarity(new_memory, intermediate)
            if sim_new_mid < threshold:
                continue

            for target in all_semantic:
                if target.id == intermediate.id:
                    continue

                sim_mid_target = self._compute_similarity(intermediate, target)
                if sim_mid_target < threshold:
                    continue

                # Check if new and target actually contradict
                result = self._heuristic_verify_and_classify(
                    new_memory, target,
                    similarity=sim_new_mid * 0.8,
                )
                if result is not None:
                    result.confidence *= 0.7  # Discount for indirect evidence
                    result.hop_chain = [intermediate.id]
                    result.reasoning = (
                        f"2-hop via '{intermediate.content[:40]}...' → "
                        + result.reasoning
                    )
                    results.append(result)

        return results

    # ─── NLP Utilities ───────────────────────────────────────────

    def _memory_text(self, memory: Memory) -> str:
        """Text used for embedding generation."""
        return (memory.content or "").strip()

    def _normalize(self, text: str) -> str:
        """Normalize for rule-based checks."""
        return re.sub(r"\s+", " ", text.lower().strip())

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"\b[\w'-]+\b", text.lower())

    def _meaningful_tokens(self, text: str) -> set[str]:
        """Tokens minus stopwords."""
        return {
            t for t in self._tokenize(text)
            if t not in self.STOPWORDS and len(t) > 1
        }

    def _extract_entities(self, text: str) -> set[str]:
        """Capitalized words (not sentence-initial) + quoted strings."""
        entities = set()
        words = text.split()
        for i, word in enumerate(words):
            cleaned = re.sub(r"[^\w]", "", word)
            if cleaned and cleaned[0].isupper() and i > 0:
                entities.add(cleaned.lower())
        for q in re.findall(r'"([^"]+)"', text):
            entities.add(q.lower())
        return entities

    def _same_topic_signal(self, a: Memory, b: Memory) -> bool:
        """
        Rough check that both memories discuss the same subject.
        Must pass before any contradiction check fires.
        """
        if a.category and b.category and a.category == b.category:
            return True

        if a.tags and b.tags:
            a_tags = {t.strip().lower() for t in a.tags if t}
            b_tags = {t.strip().lower() for t in b.tags if t}
            if a_tags & b_tags:
                return True

        shared = self._meaningful_tokens(a.content) & self._meaningful_tokens(b.content)
        return len(shared) >= 2

    def _has_transition_language(self, text: str) -> bool:
        """Word-boundary-safe transition verb detection."""
        return bool(self._TRANSITION_PATTERN.search(text))

    def _has_explicit_opposition(self, a_text: str, b_text: str) -> bool:
        """Check for antonym pairs between the two texts."""
        for left, right in self.OPPOSITE_PAIRS:
            if (left in a_text and right in b_text) or \
               (right in a_text and left in b_text):
                return True
        return False

    def _has_negation_mismatch(self, a_text: str, b_text: str) -> bool:
        """
        One statement negated, the other not. Uses regex word boundaries
        so 'not' won't match inside 'notebook' or 'nothing'.
        """
        a_neg = bool(self._NEGATION_PATTERN.search(a_text))
        b_neg = bool(self._NEGATION_PATTERN.search(b_text))
        return a_neg != b_neg

    def _has_numeric_conflict(self, a_text: str, b_text: str) -> bool:
        """Different numbers for the same topic."""
        a_nums = re.findall(r"\b\d+(?:\.\d+)?\b", a_text)
        b_nums = re.findall(r"\b\d+(?:\.\d+)?\b", b_text)
        if not a_nums or not b_nums:
            return False
        return a_nums != b_nums

    def _has_slot_replacement(self, a_text: str, b_text: str) -> bool:
        """
        Same structural template, different value.
        "deadline is march" vs "deadline is april"
        """
        a_words = self._meaningful_tokens(a_text)
        b_words = self._meaningful_tokens(b_text)
        if not a_words or not b_words:
            return False

        shared = a_words & b_words
        total = a_words | b_words
        different = total - shared

        if len(shared) < 2 or not different:
            return False

        overlap = len(shared) / len(total)
        diff_ratio = len(different) / len(total)
        return 0.30 <= overlap <= 0.85 and diff_ratio >= 0.15