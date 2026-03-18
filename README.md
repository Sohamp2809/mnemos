# Mnemos

**Multi-Agent Memory OS with Decay Engine**

A dual-memory system (episodic + semantic) with conflict resolution for multi-agent LLM applications. Benchmarkable against [MemoryAgentBench](https://github.com/HUST-AI-HYZ/MemoryAgentBench) (ICLR 2026) and [LongMemEval](https://github.com/xiaowu0162/LongMemEval) (ICLR 2025).

---

## The problem

When multiple AI agents serve the same user, they have **zero shared memory**. User says "I switched to Vue" to Agent A, but Agent B still thinks they use React. Existing memory systems treat all information equally — they store everything forever or apply naive "last-write-wins" strategies that lose important context.

## What Mnemos does differently

**1. Dual memory system** — Episodic memories (session events) decay naturally over time. Semantic memories (facts about the user) persist and are updated through conflict resolution, never silently forgotten.

**2. Typed conflict resolution** — Not all contradictions are the same. Mnemos classifies conflicts into three types and applies the right strategy automatically:

| Conflict type | Strategy | Example |
|---|---|---|
| Preference evolution | **Supersede** (archive old, keep trail) | "Now prefers Vue" → old React preference archived with history |
| Factual correction | **Replace** (delete old) | "Deadline is April, not March" → old fact removed |
| Context dependent | **Coexist** (both stay, scoped) | "Uses Python at work, JS for personal" → both active |

**3. Memory provenance** — Every memory carries a full audit trail: which agent created it, when, why, and what it replaced.

**4. Benchmark-ready** — Built-in harnesses for MemoryAgentBench and LongMemEval. Run standardized evaluations out of the box.

---

## Quick start

```bash
pip install mnemos
```

```python
from mnemos import MemoryHub, Agent, MemoryType, MemoryScope

# Create a hub
hub = MemoryHub()

# Register agents
coder = Agent("coding_assistant", hub, write=True, read=True)
planner = Agent("project_planner", hub, write=True, read=True)

# Coder learns something
coder.remember("user_123", "User prefers React",
               category="preference", tags=["framework"])

# Planner learns something contradictory
mem, conflicts = planner.remember("user_123", "User switched to Vue",
                                  category="preference", tags=["framework"])

# Conflict is detected and resolved automatically
for c in conflicts:
    print(c.summary())
    # → [supersede] preference_evolution: Archived 'User prefers React', New active: 'User switched to Vue'

# Any agent can recall the shared context
context = planner.build_context("user_123")
# → Injects only current, relevant facts into the prompt
```

---

## Architecture

```
┌────────────────────────────────────────────────────┐
│  Agents (any framework: LangChain, CrewAI, raw)    │
│  coder  │  planner  │  support  │  ...             │
└────────┬───────────┬───────────┬───────────────────┘
         │  recall() / remember()                     │
┌────────▼───────────────────────────────────────────┐
│  Python SDK                                         │
├─────────────────────────────────────────────────────┤
│  Memory Hub                                         │
│  ┌──────────┐  ┌───────────────┐  ┌──────────────┐ │
│  │  Access   │  │  Memory       │  │  Context     │ │
│  │  Control  │  │  Router       │  │  Assembler   │ │
│  └──────────┘  └───────────────┘  └──────────────┘ │
│  ┌─────────────────────┐  ┌──────────────────────┐ │
│  │  Conflict Engine     │  │  Decay Engine        │ │
│  │  detect → classify   │  │  score → prune       │ │
│  │  → resolve           │  │  → promote           │ │
│  └─────────────────────┘  └──────────────────────┘ │
│  ┌─────────────────────────────────────────────────┐│
│  │  Event Bus — broadcast changes to all agents    ││
│  └─────────────────────────────────────────────────┘│
│  ┌─────────────────────────────────────────────────┐│
│  │  Provenance Log — immutable audit trail         ││
│  └─────────────────────────────────────────────────┘│
├─────────────────────────────────────────────────────┤
│  Storage: SQLite (dev) │ Postgres (prod) │ Redis    │
└─────────────────────────────────────────────────────┘
```

---

## Dual memory system

### Episodic memory (decays)

Session summaries, interaction events, conversation fragments. These fade over time using an exponential decay formula modulated by access frequency:

```
score = (relevance × e^(-rate × days)) + min(log(1 + access_count) / 10, cap)
```

When the score drops below the archive threshold (default 0.3), the memory is archived — still queryable but no longer injected into prompts. Below the delete threshold (0.05), it's soft-deleted.

### Semantic memory (persists)

Facts about the user: identity, preferences, goals, context. These **never decay**. They are updated through the conflict resolution engine when new information arrives.

### Promotion bridge

When the same pattern appears in 3+ episodic sessions (configurable), it gets **promoted** to semantic memory. If a user mentions Python in three separate conversations, it stops being "something that came up" and becomes "a fact about this user."

---

## Benchmarking

### MemoryAgentBench (ICLR 2026)

Tests four core memory competencies:

| Competency | Datasets | What it tests |
|---|---|---|
| Accurate Retrieval (AR) | RULER NIAH, EventQA | Needle-in-haystack across chunks |
| Test-Time Learning (TTL) | RULER CWE/FWE | In-context skill acquisition |
| Long-Range Understanding (LRU) | InfBench, LongMemEval | Global comprehension of 100K+ tokens |
| Conflict Resolution (CR) | FactConsolidation (1/2/3-hop) | Handle contradictory facts |

```python
from mnemos.benchmarks.mabench import MABenchHarness

harness = MABenchHarness(hub, llm_backend)
report = harness.run_dataset("factconsolidation_1hop", "data/fc_1hop.json")
harness.print_report(report)

# Output:
#   Overall accuracy: 73.2%
#   By competency:
#     Conflict Resolution      73.2%
#   Avg latency: 142ms
#   Avg memory tokens: 487
```

### LongMemEval (ICLR 2025)

Tests five long-term memory abilities:

| Ability | What it tests |
|---|---|
| Information Extraction (IE) | Recall facts from sessions |
| Multi-Session Reasoning (MR) | Synthesize across sessions |
| Knowledge Updates (KU) | Track changing user info |
| Temporal Reasoning (TR) | Use timestamps and time references |
| Abstention (ABS) | Refuse unanswerable questions |

```python
from mnemos.benchmarks.longmemeval import LongMemEvalHarness

harness = LongMemEvalHarness(hub, llm_backend)
report = harness.run("data/longmemeval_s_cleaned.json")
harness.print_report(report)

# Export for GPT-4o judge evaluation
harness.export_for_judge(report, "outputs/predictions.jsonl")
# Then run: python evaluate_qa.py gpt-4o outputs/predictions.jsonl oracle.json
```

---

## Configuration

```python
from mnemos.decay.engine import DecayConfig

config = DecayConfig(
    decay_rate=0.05,           # How fast episodic memories fade
    archive_threshold=0.3,     # Below this → not injected into prompts
    delete_threshold=0.05,     # Below this → soft-deleted
    promotion_count=3,         # Sessions before episodic → semantic
    max_episodic_per_user=200, # Hard cap on episodic memory count
)

hub = MemoryHub(decay_config=config)
```

---

## Running tests

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run all tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=mnemos --cov-report=term-missing
```

---

## Project structure

```
mnemos/
├── mnemos/
│   ├── core/           # Memory model, Hub, Agent interface
│   ├── decay/          # Decay engine (scoring, pruning, promotion)
│   ├── conflict/       # Conflict detector + resolver
│   ├── storage/        # SQLite, Postgres, Redis backends
│   ├── integrations/   # LangChain, CrewAI adapters
│   └── benchmarks/     # MemoryAgentBench + LongMemEval harnesses
├── tests/
├── examples/
│   └── multi_agent_demo.py
├── benchmarks/         # Benchmark data and scripts
└── docs/
```

---

## Roadmap

- [x] Core dual-memory system with decay engine
- [x] Conflict detection and typed resolution
- [x] Provenance tracking
- [x] SQLite storage backend
- [x] MemoryAgentBench evaluation harness
- [x] LongMemEval evaluation harness
- [ ] Embedding-based conflict detection (sentence-transformers)
- [ ] LLM-based conflict classification (GPT-4o / Claude)
- [ ] Postgres backend with pgvector
- [ ] Redis caching layer
- [ ] LangChain memory adapter
- [ ] CrewAI memory adapter
- [ ] Published benchmark results vs Mem0 and Zep
- [ ] Memory visualization dashboard

---

## Contributing

Contributions welcome. The highest-impact areas right now:

1. **Embedding integration** — Replace heuristic similarity with real vector search
2. **Benchmark results** — Run evaluations and publish comparative numbers
3. **Framework adapters** — LangChain, CrewAI, AutoGen integrations
4. **Storage backends** — Postgres with pgvector, Redis caching

---

## Citation

If you use Mnemos in your research:

```bibtex
@software{mnemos2026,
    title={Mnemos: Multi-Agent Memory OS with Decay Engine},
    year={2026},
    url={https://github.com/mnemos-ai/mnemos},
}
```

---

## License

MIT
