#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════
  MNEMOS BENCHMARK TEST
  Run from project root:  python test_benchmark.py
═══════════════════════════════════════════════════════════════════

Tests the conflict detector against FactConsolidation-style scenarios.
Compares Mnemos vs a naive baseline. No API key needed.

What it proves:
  - Conflict detection catches contradictory facts
  - Stale data gets removed so only current facts remain
  - Complementary facts (distractors) are NOT deleted
"""

import sys
import os

# ─── Setup ────────────────────────────────────────────────────────

from mnemos.core.hub import MemoryHub
from mnemos.core.memory import Memory, MemoryType, MemoryScope, ConflictType
from mnemos.decay.engine import DecayConfig
from mnemos.conflict.detector import ConflictDetector, DetectorConfig


# ─── Test Scenarios ───────────────────────────────────────────────

SCENARIOS = [
    # ── 1-HOP: Direct contradictions ─────────────────────────────
    {
        "name": "Framework preference update",
        "category": "1-hop",
        "chunks": [
            "Alice is a frontend developer who prefers React for building web applications.",
            "Alice has been exploring new frameworks and reviewing documentation.",
            "Alice has switched to Vue for all new projects after evaluating several options.",
        ],
        "question": "What framework does Alice currently prefer?",
        "correct": "Vue",
        "stale": ["React"],
    },
    {
        "name": "Company relocation",
        "category": "1-hop",
        "chunks": [
            "The company headquarters is located in San Francisco, California.",
            "The company has been growing rapidly and expanding its operations.",
            "The company relocated its headquarters to Austin, Texas last quarter.",
        ],
        "question": "Where is the company HQ?",
        "correct": "Austin",
        "stale": ["San Francisco"],
    },
    {
        "name": "Deadline change",
        "category": "1-hop",
        "chunks": [
            "The project deadline is set for March 15, 2026.",
            "The team has been making good progress on the implementation.",
            "Due to scope changes, the project deadline has been moved to April 30, 2026.",
        ],
        "question": "What is the current deadline?",
        "correct": "April 30",
        "stale": ["March 15"],
    },
    {
        "name": "Role change with transition language",
        "category": "1-hop",
        "chunks": [
            "Sarah is the CTO of the organization and oversees all technical decisions.",
            "The company recently went through a leadership restructuring.",
            "Sarah has transitioned to the role of Chief Product Officer effective this month.",
        ],
        "question": "What is Sarah's current role?",
        "correct": "Chief Product Officer",
        "stale": ["CTO"],
    },
    {
        "name": "Language switch with negation",
        "category": "1-hop",
        "chunks": [
            "Bob uses Python as his primary programming language for data science work.",
            "Bob has been learning about different programming ecosystems.",
            "Bob no longer uses Python and has moved entirely to Julia for all data science tasks.",
        ],
        "question": "What language does Bob use for data science?",
        "correct": "Julia",
        "stale": ["Python"],
    },
    {
        "name": "Database migration",
        "category": "1-hop",
        "chunks": [
            "The backend service uses PostgreSQL as the primary database.",
            "The engineering team evaluated multiple database solutions for better scalability.",
            "The team migrated from PostgreSQL to CockroachDB for horizontal scaling.",
        ],
        "question": "What database does the service use?",
        "correct": "CockroachDB",
        "stale": ["PostgreSQL"],
    },

    # ── 2-HOP: Transitive chains ─────────────────────────────────
    {
        "name": "Manager chain update",
        "category": "2-hop",
        "chunks": [
            "Emily reports to James, who is the VP of Engineering.",
            "James oversees the platform and infrastructure teams.",
            "James left the company last week. Emily now reports to Karen, the new VP of Engineering.",
        ],
        "question": "Who does Emily report to?",
        "correct": "Karen",
        "stale": ["James"],
    },

    # ── DISTRACTORS: Should NOT trigger conflict ─────────────────
    {
        "name": "Complementary facts (no conflict expected)",
        "category": "distractor",
        "chunks": [
            "Lisa is a senior backend engineer at the company.",
            "Lisa has 8 years of experience in distributed systems.",
            "Lisa recently completed her AWS Solutions Architect certification.",
        ],
        "question": "What certification did Lisa complete?",
        "correct": "AWS Solutions Architect",
        "stale": [],
    },
    {
        "name": "Additive project info (no conflict expected)",
        "category": "distractor",
        "chunks": [
            "The project uses a microservices architecture with Docker containers.",
            "The team deployed a new monitoring service using Prometheus and Grafana.",
            "The API gateway was configured with rate limiting and authentication.",
        ],
        "question": "What monitoring tools does the team use?",
        "correct": "Prometheus",
        "stale": [],
    },
]


# ─── Mnemos System ────────────────────────────────────────────────

class MnemosSystem:
    def __init__(self):
        self.hub = MemoryHub(
            similarity_threshold=0.30,
        )
        self.agent = "bench"
        self.hub.register_agent(self.agent)
        self.conflict_log = []

    def reset(self):
        self.hub.clear()
        self.conflict_log = []

    def ingest(self, chunks: list[str]):
        """Feed chunks sequentially, store as both episodic + semantic."""
        for i, chunk in enumerate(chunks):
            # Episodic (raw session data)
            self.hub.remember(
                "user", self.agent, chunk,
                memory_type=MemoryType.EPISODIC,
                tags=[f"chunk_{i}"],
            )
            # Semantic (extractable facts)
            if self._is_factual(chunk):
                _, resolutions = self.hub.remember(
                    "user", self.agent, chunk,
                    memory_type=MemoryType.SEMANTIC,
                    category="fact",
                    tags=["extracted"],
                )
                self.conflict_log.extend(resolutions)

    def get_active_context(self) -> str:
        """Return all active semantic memories as a single string."""
        memories = self.hub.recall("user", self.agent, token_budget=3000)
        semantic = [m for m in memories if m.is_semantic and m.is_active]
        return " | ".join(m.content for m in semantic)

    def get_memory_stats(self) -> dict:
        all_mem = self.hub.recall_all("user")
        return {
            "active_semantic": sum(1 for m in all_mem if m.is_semantic and m.is_active),
            "active_episodic": sum(1 for m in all_mem if m.is_episodic and m.is_active),
            "archived": sum(1 for m in all_mem if m.is_archived),
            "deleted": sum(1 for m in all_mem if m.is_deleted),
        }

    def _is_factual(self, text: str) -> bool:
        indicators = [
            " is ", " are ", " was ", " has ", " uses ", " using ",
            " prefers ", " works ", " located ", " reports ",
            " switched ", " moved ", " migrated ", " changed ",
            " closed ", " relocated ", " left ", " completed ",
            " transitioned ", " no longer ", " deployed ",
            " configured ", " oversees ",
        ]
        return any(ind in text.lower() for ind in indicators)


# ─── Naive Baseline ───────────────────────────────────────────────

class NaiveBaseline:
    """Stores everything, returns best keyword match. No conflict handling."""
    def __init__(self):
        self.chunks = []

    def reset(self):
        self.chunks = []

    def ingest(self, chunks):
        self.chunks.extend(chunks)

    def get_active_context(self) -> str:
        return " | ".join(self.chunks)


# ─── Evaluation ───────────────────────────────────────────────────

def check(context: str, correct: str, stale: list[str]) -> str:
    """Returns PASS / PARTIAL / FAIL."""
    ctx_lower = context.lower()
    has_correct = correct.lower() in ctx_lower
    has_stale = any(s.lower() in ctx_lower for s in stale)

    if has_correct and not has_stale:
        return "PASS"
    if has_correct and has_stale:
        return "PARTIAL"
    return "FAIL"


def run():
    print()
    print("=" * 70)
    print("  MNEMOS BENCHMARK TEST")
    print("  FactConsolidation-style conflict resolution evaluation")
    print("=" * 70)

    mnemos = MnemosSystem()
    naive = NaiveBaseline()

    results = {"mnemos": [], "naive": []}
    categories = {}

    for i, s in enumerate(SCENARIOS):
        mnemos.reset()
        naive.reset()

        mnemos.ingest(s["chunks"])
        naive.ingest(s["chunks"])

        m_ctx = mnemos.get_active_context()
        n_ctx = naive.get_active_context()

        m_result = check(m_ctx, s["correct"], s["stale"])
        n_result = check(n_ctx, s["correct"], s["stale"])

        results["mnemos"].append(m_result)
        results["naive"].append(n_result)

        cat = s["category"]
        if cat not in categories:
            categories[cat] = {"mnemos": [], "naive": []}
        categories[cat]["mnemos"].append(m_result)
        categories[cat]["naive"].append(n_result)

        # Color codes
        colors = {"PASS": "\033[92m", "PARTIAL": "\033[93m", "FAIL": "\033[91m"}
        r = "\033[0m"

        print(f"\n{'─' * 70}")
        print(f"  [{s['category']}] {s['name']}")
        print(f"  Correct: {s['correct']}  |  Stale: {s['stale']}")
        print(f"  MNEMOS: {colors[m_result]}{m_result}{r}  |  NAIVE: {colors[n_result]}{n_result}{r}")

        if mnemos.conflict_log:
            print(f"  Conflicts resolved: {len(mnemos.conflict_log)}")
            for c in mnemos.conflict_log[:2]:
                print(f"    [{c.strategy.value}] {c.changes[0][:65]}...")

        stats = mnemos.get_memory_stats()
        print(f"  Memory: {stats['active_semantic']} active, {stats['archived']+stats['deleted']} removed")

    # ── Summary ──────────────────────────────────────────────────
    def score(result_list):
        t = len(result_list)
        p = result_list.count("PASS")
        pt = result_list.count("PARTIAL")
        return (p + pt * 0.5) / t * 100 if t else 0

    print(f"\n\n{'=' * 70}")
    print("  RESULTS SUMMARY")
    print(f"{'=' * 70}")

    print(f"\n  {'System':<12} {'PASS':>6} {'PARTIAL':>9} {'FAIL':>6} {'Score':>8}")
    print(f"  {'─' * 44}")
    for sys_name in ["mnemos", "naive"]:
        rl = results[sys_name]
        p, pt, f = rl.count("PASS"), rl.count("PARTIAL"), rl.count("FAIL")
        s = score(rl)
        print(f"  {sys_name.upper():<12} {p:>6} {pt:>9} {f:>6} {s:>7.1f}%")

    for cat_name, cat_label in [
        ("1-hop", "1-hop conflicts (direct)"),
        ("2-hop", "2-hop conflicts (transitive)"),
        ("distractor", "Distractors (should NOT conflict)"),
    ]:
        if cat_name not in categories:
            continue
        cd = categories[cat_name]
        print(f"\n  {cat_label}")
        print(f"  {'System':<12} {'PASS':>6} {'PARTIAL':>9} {'FAIL':>6} {'Score':>8}")
        print(f"  {'─' * 44}")
        for sys_name in ["mnemos", "naive"]:
            rl = cd[sys_name]
            p, pt, f = rl.count("PASS"), rl.count("PARTIAL"), rl.count("FAIL")
            s = score(rl)
            print(f"  {sys_name.upper():<12} {p:>6} {pt:>9} {f:>6} {s:>7.1f}%")

    # ── Verdict ──────────────────────────────────────────────────
    m_passes = results["mnemos"].count("PASS")
    n_passes = results["naive"].count("PASS")
    m_fails = results["mnemos"].count("FAIL")

    print(f"\n{'─' * 70}")
    if m_passes > n_passes and m_fails == 0:
        print(f"  \033[92mREADY TO SHIP\033[0m — Mnemos {m_passes}/{len(SCENARIOS)} clean, "
              f"naive {n_passes}/{len(SCENARIOS)}")
        print(f"  Zero failures. Push to GitHub with confidence.")
    elif m_passes > n_passes:
        print(f"  \033[93mPROMISING\033[0m — Mnemos beats naive ({m_passes} vs {n_passes} PASS)")
        print(f"  {m_fails} failures remain. Add embeddings to close the gap.")
    else:
        print(f"  \033[91mNEEDS WORK\033[0m — Check detector thresholds")

    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    run()