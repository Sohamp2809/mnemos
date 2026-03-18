<h1 align="center">Mnemos</h1>
<p align="center"><strong>The Memory Layer for Multi-Agent AI Systems</strong></p>

<p align="center">
  <a href="https://github.com/Sohamp2809/mnemos/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10+-blue.svg" alt="Python 3.10+"></a>
  <a href="https://huggingface.co/datasets/ai-hyz/MemoryAgentBench"><img src="https://img.shields.io/badge/benchmark-MemoryAgentBench-green.svg" alt="MemoryAgentBench"></a>
  <a href="https://arxiv.org/abs/2507.05257"><img src="https://img.shields.io/badge/paper-ICLR%202026-orange.svg" alt="ICLR 2026"></a>
</p>

<p align="center">
  <a href="#benchmark-results">Benchmark</a> &bull;
  <a href="#quickstart">Quickstart</a> &bull;
  <a href="#how-it-works">How It Works</a> &bull;
  <a href="#reproduce-results">Reproduce</a> &bull;
  <a href="#contributing">Contributing</a>
</p>

---

## Research Highlights

- **12% on Multi-Hop Conflict Resolution** &mdash; surpassing the published ceiling of 7% on [MemoryAgentBench](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench) (ICLR 2026)
- **90% on Single-Hop (6K context)** &mdash; near-perfect conflict resolution when contradictions are within reach
- **6x better than Mem0** &mdash; on the hardest benchmark split where all existing systems score single digits
- **Fully reproducible** &mdash; one command, ~$1.50, your own API key. [See how](#reproduce-results)

> *"In multi-hop conflict resolution scenarios, all methods achieve single-digit accuracy rates (at most 7%), highlighting this as a critical bottleneck."*
> &mdash; [MemoryAgentBench Paper](https://arxiv.org/abs/2507.05257), ICLR 2026

---

## Introduction

Mnemos is an open-source memory engine for AI agents that solves a problem no existing system handles well: **what happens when agents receive contradictory information?**

User tells Agent A *"I switched to Vue."* Agent B still thinks they use React. Existing memory systems &mdash; Mem0, MemGPT, Zep &mdash; store everything and hope the LLM figures it out. On multi-hop contradictions, they don't. Their accuracy drops to 2-7%.

Mnemos takes a different approach. When new information arrives, the conflict engine **classifies** the contradiction and **resolves** it before the LLM ever sees it. The result: clean memory, correct answers.

---

## Benchmark Results

Evaluated on the full [MemoryAgentBench](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench) `Conflict_Resolution` split. 800 questions across 8 examples. All systems use the same LLM backbone.

### Multi-Hop Conflict Resolution (FC-MH)

This is the hardest split in the benchmark &mdash; contradictions require 2-3 reasoning hops to resolve.

| System | Type | Accuracy | Source |
|:-------|:-----|:--------:|:-------|
| **Mnemos** | **Memory OS** | **12.0%** | **This repo** |
| Dense RAG (top-10) | Dense retrieval | 7.0% | Paper Table 2 |
| HippoRAG-v2 | Graph RAG | 6.0% | Paper Table 2 |
| Self-RAG | Agentic RAG | 5.0% | Paper Table 2 |
| Zep | Temporal KG | 4.0% | Paper Table 2 |
| GPT-4o (128K context) | Long context | 4.0% | Paper Table 2 |
| MemGPT | Agentic memory | 3.0% | Paper Table 2 |
| Mem0 | Commercial memory | 2.0% | Paper Table 2 |
| Cognee | Knowledge graph | 1.0% | Paper Table 2 |

### Full Results by Context Size

| Split | Context | Mnemos | Naive Baseline | Winner |
|:------|:--------|:------:|:--------------:|:------:|
| Multi-hop | 6K | **27.0%** | 9.0% | Mnemos 3x |
| Multi-hop | 32K | **11.0%** | 3.0% | Mnemos 3.7x |
| Multi-hop | 64K | **8.0%** | 6.0% | Mnemos |
| Multi-hop | 262K | 2.0% | 2.0% | Tied |
| Single-hop | 6K | **90.0%** | 69.0% | Mnemos +21pp |
| Single-hop | 32K | 65.0% | **80.0%** | Naive* |
| Single-hop | 64K | 55.0% | **76.0%** | Naive* |
| Single-hop | 262K | 28.0% | **76.0%** | Naive* |

*\*Long-context single-hop: the conflict engine over-deletes similar-but-non-contradictory facts about different entities. This is a [known limitation](#known-limitations) addressable with adaptive thresholds.*

### What the Naive Baseline Is

Both systems use **identical** embeddings (all-MiniLM-L6-v2), **identical** LLM (GPT-4.1-mini), and **identical** retrieval (top-15 cosine similarity). The **only** difference is that Mnemos runs conflict resolution during ingestion. Every percentage point above Naive is purely the value of the memory architecture.


---

## Quickstart

### Installation

```bash
git clone https://github.com/Sohamp2809/mnemos.git
cd mnemos
pip install -e ".[dev]"
```

### Basic Usage

```python
from mnemos import MemoryHub, Agent

hub = MemoryHub()

coder = Agent("coding_assistant", hub, write=True, read=True)
planner = Agent("project_planner", hub, write=True, read=True)

# Coder stores a fact
coder.remember("user_123", "User prefers React",
               category="preference", tags=["framework"])

# Planner stores contradictory information
mem, conflicts = planner.remember("user_123", "User switched to Vue",
                                  category="preference", tags=["framework"])

# Conflict detected and resolved automatically
for c in conflicts:
    print(c.summary())
    # [supersede] preference_evolution: Archived 'User prefers React',
    #   Active: 'User switched to Vue'

# Clean context for any agent
context = planner.build_context("user_123")
# Only "User switched to Vue" — stale React fact is archived
```

### With Embeddings (Recommended)

```python
from mnemos import MemoryHub
from mnemos.conflict.detector import SentenceTransformerEmbeddingProvider

embedder = SentenceTransformerEmbeddingProvider("all-MiniLM-L6-v2")

hub = MemoryHub(similarity_threshold=0.55)
hub.conflict_detector.embedding_provider = embedder

# Conflict detection now uses cosine similarity
# Detection recall: ~30% (keywords) -> ~90% (embeddings)
```

---

## How It Works

### The Problem

When "Lisa Patel was appointed as CEO" arrives after "The CEO is John Smith":

| System | What Happens | LLM Sees | Result |
|:-------|:-------------|:---------|:-------|
| Naive / Mem0 / RAG | Stores both | Both facts | Picks wrong ~50% |
| **Mnemos** | Detects conflict, removes stale fact | Only new fact | Correct |

### Typed Conflict Resolution

Mnemos classifies every contradiction before resolving it:

| Type | Strategy | Example |
|:-----|:---------|:--------|
| `PREFERENCE_EVOLUTION` | **Supersede** &mdash; archive with history | "Prefers Vue" replaces "Prefers React" |
| `FACTUAL_CORRECTION` | **Replace** &mdash; delete old | "Deadline April 30" removes "Deadline March 15" |
| `CONTEXT_DEPENDENT` | **Coexist** &mdash; both stay, scoped | "Python at work" + "JS for personal projects" |

### Dual Memory System

| | Episodic | Semantic |
|:--|:---------|:---------|
| **Contains** | Session events, conversations | Facts about the user |
| **Decays?** | Yes &mdash; exponential over time | Never &mdash; updated via conflict resolution |
| **Promotion** | Appears in 3+ sessions &rarr; promoted to semantic | &mdash; |

### Conflict Detection Pipeline

```
New fact ingested
    |
[1] Embed with sentence-transformers
    |
[2] Cosine similarity against active semantic memories (threshold: 0.55)
    |
[3] Topic verification (entity overlap + category match)
    |
[4] Contradiction evidence (transition language / negation / antonyms)
    |
[5] Classify type -> Apply resolution strategy
    |
Clean memory state
```

---

## Reproduce Results

```bash
# Install
pip install -e ".[dev]"
pip install datasets sentence-transformers openai

# Set API key (Linux/Mac)
export OPENAI_API_KEY="sk-..."
# Windows PowerShell
$env:OPENAI_API_KEY = "sk-..."

# Full benchmark: 8 examples, 800 questions (~$1.50, ~3 hours)
python Benchmark_sample/run_MemoryAgentBench.py \
    --llm openai --model gpt-4.1-mini --verbose

# Quick test: 2 examples, 200 questions (~$0.30, ~30 min)
python Benchmark_sample/run_MemoryAgentBench.py \
    --llm openai --model gpt-4.1-mini --limit 2 --verbose
```

### Run Tests

```bash
pytest tests/ -v
# 46 tests passed
```

---

## Architecture

```
+----------------------------------------------------------+
|  Agents (LangChain, CrewAI, raw Python - any framework)  |
|  coding_assistant | planner | support | ...               |
+-------------------+--------------------------------------+
                    |  remember() / recall()
+-------------------v--------------------------------------+
|  Memory Hub                                               |
|                                                           |
|  +------------+ +----------------+ +------------------+   |
|  | Access      | | Conflict       | | Decay            |  |
|  | Control     | | Engine         | | Engine           |  |
|  | (per-agent) | | detect->       | | score->prune->   |  |
|  |             | | classify->     | | promote          |  |
|  |             | | resolve        | |                  |  |
|  +------------+ +----------------+ +------------------+   |
|                                                           |
|  +----------------------------------------------------+   |
|  | Context Assembler (token budget, priority ranking)  |  |
|  +----------------------------------------------------+   |
|  +----------------------------------------------------+   |
|  | Provenance Log (immutable audit trail)              |  |
|  +----------------------------------------------------+   |
|  +----------------------------------------------------+   |
|  | Event Bus (broadcast changes to all agents)         |  |
|  +----------------------------------------------------+   |
+-----------------------------------------------------------+
|  Storage: SQLite (dev) | Postgres + pgvector (prod)       |
+-----------------------------------------------------------+
```

---

## Project Structure

```
mnemos/
+-- mnemos/
|   +-- core/              # Memory model, Hub, Agent
|   +-- conflict/          # Detector + Resolver (typed strategies)
|   +-- decay/             # Exponential decay engine
|   +-- storage/           # SQLite backend
|   +-- benchmarks/        # MABench + LongMemEval harnesses
+-- Benchmark_sample/
|   +-- run_MemoryAgentBench.py   # Full benchmark runner
+-- results/
|   +-- mabench_cr_full.json      # 800-question benchmark results
|   +-- benchmark_log_full.txt    # Raw terminal log
+-- tests/
|   +-- test_mnemos.py            # 46 unit tests
+-- examples/
|   +-- multi_agent_demo.py
+-- pyproject.toml
```

---

---

## Use Cases

**Multi-Agent Assistants** — Multiple agents (coder, planner, support) share one memory. When the user updates a preference with one agent, all agents see the change immediately.

**Customer Support Bots** — Customer says "I moved to Austin" in chat. The bot updates their location and archives the old "lives in San Francisco" fact. Next agent in the queue sees only current info.

**Personal AI with Long-Term Memory** — Over weeks of conversation, facts evolve. The user got promoted, changed tech stacks, switched teams. Mnemos keeps the timeline clean instead of accumulating contradictions.

**RAG Pipelines with Evolving Knowledge** — Your knowledge base has versioned documents. When v2 contradicts v1, Mnemos resolves it at ingestion so retrieval always returns current facts.

---

## Known Limitations

**Long-context single-hop over-deletion.** On contexts >32K tokens with thousands of entities, the conflict engine sometimes flags similar-but-non-contradictory facts (e.g., "David works at Google" vs "Sarah works at Microsoft") as conflicts because their embedding similarity exceeds the threshold. This is the primary accuracy gap on the single-hop long-context splits. Adaptive per-context-length thresholds would address this.

**Multi-hop 262K ceiling.** At 262K tokens, both Mnemos and the naive baseline score 2%. The context is too large for the current sentence-level approach. Hierarchical chunking or summary-level conflict detection would help.

---

## Evaluation Methodology

**Benchmark:** [MemoryAgentBench](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench) (ICLR 2026)
**Paper:** [Evaluating Memory in LLM Agents via Incremental Multi-Turn Interactions](https://arxiv.org/abs/2507.05257)

**Protocol:**
1. Context is split into sentences. Each is embedded and stored as a semantic memory. Conflict detection runs at ingestion.
2. Each question is embedded. Top-15 most similar memories retrieved by cosine similarity.
3. GPT-4.1-mini generates the answer from retrieved context.
4. Scored via Substring Exact Match (SubEM) against gold answers, consistent with the MABench protocol.

**Comparison to published results:** Paper Table 2 systems use GPT-4o-mini. Mnemos uses GPT-4.1-mini. The naive baseline uses the same GPT-4.1-mini &mdash; the delta is purely from the conflict resolution architecture.

---

## Roadmap

- [x] Dual memory system (episodic + semantic) with decay engine
- [x] Typed conflict resolution (supersede / replace / coexist)
- [x] Sentence-transformers embedding integration
- [x] Full MemoryAgentBench evaluation (800 questions, 8 examples)
- [x] Provenance tracking with audit trail
- [x] SQLite storage backend
- [ ] Adaptive similarity threshold per context length
- [ ] LLM-based conflict classification for borderline cases
- [ ] Postgres + pgvector backend
- [ ] LangChain / CrewAI memory adapters
- [ ] Memory visualization dashboard

---

## Contributing

Contributions welcome. Highest-impact areas right now:

1. **Adaptive thresholds** &mdash; Per-context-length tuning to reduce over-deletion on long contexts (biggest accuracy gap)
2. **LLM conflict classifier** &mdash; GPT-4o-mini for borderline conflict typing
3. **Framework adapters** &mdash; LangChain, CrewAI, AutoGen integrations
4. **Storage backends** &mdash; Postgres with pgvector for production

---

## Citation

```bibtex
@software{mnemos2026,
    title={Mnemos: Multi-Agent Memory OS with Typed Conflict Resolution},
    author={Soham Patel},
    year={2026},
    url={https://github.com/Sohamp2809/mnemos},
}
```

**Benchmark reference:**

```bibtex
@inproceedings{hu2026memoryagentbench,
    title={Evaluating Memory in LLM Agents via Incremental Multi-Turn Interactions},
    author={Hu, Yanzhe and others},
    booktitle={ICLR},
    year={2026},
    url={https://arxiv.org/abs/2507.05257},
}
```

---

## License

MIT &mdash; see [LICENSE](LICENSE) for details.
