"""Procedural / anticipatory memory — the 'striatal' habit system.

Learns which topic-state tends to follow which (decayed transition counts) and,
given the current state, predicts the next state(s) and prefetches their content
during the agent's think-time. Inert for one-shot QA accuracy; its value is timing
on sequential workloads. Thin wrapper over the existing transition+prefetch stack.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from v9.transitions import TransitionModel
from v9.simulation import ForwardSimulator
from v9.prefetch import PrefetchCoordinator
from v9.mem_store import MemStore

EPOCH = 1_780_000_000.0


class ProceduralMemory:
    def __init__(self, fact_source, global_scope: str = "__global__", min_probability: float = 0.05):
        self.store = MemStore()
        self.model = TransitionModel(self.store, global_scope=global_scope)
        self.sim = ForwardSimulator(self.model)
        self.pf = PrefetchCoordinator(min_probability=min_probability, fact_source=fact_source)
        self.global_scope = global_scope
        self._clock = EPOCH

    def learn(self, user_id: str, state_sequence: list[str]) -> int:
        """Record one observed topic-state sequence (a 'session') into the model."""
        n = self.model.process_session(user_id, state_sequence, now=self._clock)
        self.store.increment_session_count(user_id)
        self._clock += 600
        return n

    def prefetch_next(self, user_id: str, current_state: str):
        """Predict the next state(s) and warm the prefetch cache (off critical path)."""
        preds = self.sim.predict_entropy_adaptive(user_id, current_state, max_k=3, now=self._clock)
        self.pf.prefetch(preds)
        return preds

    def consume(self, state: str):
        """Serve the state that actually arrived: (bundle, hit?)."""
        return self.pf.consume(state)
