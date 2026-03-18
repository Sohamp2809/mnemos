"""
Mnemos — Multi-Agent Memory OS with Decay Engine

A dual-memory system (episodic + semantic) with conflict resolution
for multi-agent LLM applications. Benchmarkable against MemoryAgentBench
and LongMemEval.

Key concepts:
    - Episodic memory: session events that decay over time
    - Semantic memory: persistent facts about the user (updated, never decayed)
    - Conflict engine: detects and resolves contradictions across agents
    - Provenance: every memory carries a full audit trail
"""

__version__ = "0.1.0"
__author__ = "Mnemos Contributors"

from mnemos.core.memory import Memory, MemoryType, ConflictType
from mnemos.core.hub import MemoryHub
from mnemos.core.agent import Agent
from mnemos.decay.engine import DecayEngine
from mnemos.conflict.detector import ConflictDetector
from mnemos.conflict.resolver import ConflictResolver

__all__ = [
    "Memory",
    "MemoryType",
    "ConflictType",
    "MemoryHub",
    "Agent",
    "DecayEngine",
    "ConflictDetector",
    "ConflictResolver",
]
