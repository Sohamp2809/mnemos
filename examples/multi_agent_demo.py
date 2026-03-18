"""
Multi-agent demo — shows how three agents share and manage memory
for the same user, with conflict detection and resolution.

Run: python examples/multi_agent_demo.py
"""

from mnemos.core.hub import MemoryHub
from mnemos.core.agent import Agent
from mnemos.core.memory import MemoryType, MemoryScope
from mnemos.decay.engine import DecayConfig


def main():
    print("=" * 60)
    print("  MNEMOS — Multi-Agent Memory Demo")
    print("=" * 60)

    # Initialize hub with custom decay settings
    hub = MemoryHub(decay_config=DecayConfig(
        decay_rate=0.05,
        promotion_count=3,
    ))

    # Register three agents with different roles
    coder = Agent("coding_assistant", hub, write=True, read=True)
    planner = Agent("project_planner", hub, write=True, read=True)
    support = Agent("support_bot", hub, write=False, read=True)  # Read-only

    user_id = "user_alice"

    # ── Session 1: Coder learns about Alice ──────────────────────
    print("\n[Session 1] Coder agent interacts with Alice\n")

    mem1, _ = coder.remember(
        user_id, "User prefers React for frontend development",
        category="preference", tags=["framework", "frontend"],
    )
    print(f"  Stored: {mem1.content}")

    mem2, _ = coder.remember(
        user_id, "User works at Acme Corp as a senior engineer",
        category="identity", tags=["company", "role"],
    )
    print(f"  Stored: {mem2.content}")

    coder.remember(
        user_id, "Discussed setting up CI/CD pipeline",
        memory_type=MemoryType.EPISODIC,
        tags=["devops", "ci"],
    )
    print("  Stored: [episodic] CI/CD discussion")

    # ── Session 2: Planner learns something contradictory ────────
    print("\n[Session 2] Planner agent interacts with Alice\n")

    mem3, resolutions = planner.remember(
        user_id, "User has switched to Vue for all new projects",
        category="preference", tags=["framework", "frontend"],
    )
    print(f"  Stored: {mem3.content}")
    if resolutions:
        for r in resolutions:
            print(f"  Conflict resolved: {r.summary()}")
    else:
        print("  (No conflicts detected at heuristic threshold)")

    planner.remember(
        user_id, "Project deadline is March 30, 2026",
        category="goal", tags=["deadline", "project"],
    )
    print("  Stored: Project deadline")

    # ── Session 3: Context-dependent memory ──────────────────────
    print("\n[Session 3] Coder adds context-dependent preference\n")

    coder.remember(
        user_id, "Uses Python for backend and data work",
        category="preference", tags=["language"],
        context_scope="work",
    )
    print("  Stored: Python (context: work)")

    coder.remember(
        user_id, "Uses Rust for personal side projects",
        category="preference", tags=["language"],
        context_scope="personal",
    )
    print("  Stored: Rust (context: personal)")

    # ── Support agent reads shared context ───────────────────────
    print("\n[Support agent recalls context for Alice]\n")

    context = support.build_context(user_id, token_budget=500)
    print(context)

    # ── Show all memories ────────────────────────────────────────
    print("\n[All memories for Alice]\n")
    all_memories = hub.recall_all(user_id)
    for m in all_memories:
        status = "ACTIVE" if m.is_active else ("ARCHIVED" if m.is_archived else "DELETED")
        scope = f"({m.context_scope})" if m.context_scope else ""
        print(f"  [{status:8s}] [{m.memory_type.value:8s}] {m.content} {scope}")

    # ── Run decay tick ───────────────────────────────────────────
    print("\n[Running decay tick]\n")
    result = hub.run_decay_tick(user_id)
    print(f"  Result: {result.summary()}")

    # ── Event log ────────────────────────────────────────────────
    print(f"\n[Event log: {len(hub._event_log)} events]\n")
    for event in hub._event_log[-5:]:
        print(f"  {event.event_type}: agent={event.source_agent} details={event.details}")

    print("\n" + "=" * 60)
    print("  Demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
