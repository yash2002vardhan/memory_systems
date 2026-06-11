"""Prefetch coordinator: turn predictions into ready-to-inject context.

After each message, context bundles are built for the predicted next states
and parked in a cache. When the next message (or next agent in a pipeline)
arrives, its state's context is — if the prediction was right — already
sitting in memory: a cache hit instead of a blocking retrieval round-trip.

Token management: bundles are built within a token budget, allocated across
predicted states proportional to their probability, so anticipation never
floods the context window.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kgmm.graph import GraphStore
from kgmm.simulation import Prediction


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


@dataclass
class ContextBundle:
    node: str
    probability: float  # probability the prediction carried (1.0 for reactive fetches)
    facts: list[str] = field(default_factory=list)

    @property
    def token_estimate(self) -> int:
        return sum(estimate_tokens(f) for f in self.facts)

    def render(self) -> str:
        header = f"[context: {self.node}]"
        return "\n".join([header, *self.facts])


@dataclass
class PrefetchStats:
    hits: int = 0
    misses: int = 0
    prefetched_bundles: int = 0
    wasted_bundles: int = 0  # prefetched but never consumed

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class PrefetchCoordinator:
    def __init__(
        self,
        store: GraphStore,
        token_budget: int = 2000,
        min_probability: float = 0.4,
        max_facts_per_node: int = 12,
        fact_source=None,
    ):
        self.store = store
        self.token_budget = token_budget
        self.min_probability = min_probability
        self.max_facts_per_node = max_facts_per_node
        # Optional content backend: callable (node) -> list[str] of facts.
        # Lets a semantic store (e.g. Graphiti) supply bundle content while
        # this coordinator keeps deciding when and for what to fetch.
        self.fact_source = fact_source
        self._cache: dict[str, ContextBundle] = {}
        self.stats = PrefetchStats()

    # --- building context ---------------------------------------------------

    def build_bundle(self, node: str, probability: float = 1.0) -> ContextBundle:
        """Reactive retrieval: assemble semantic context for one node."""
        facts: list[str] = []
        if self.fact_source is not None:
            facts = list(self.fact_source(node))[: self.max_facts_per_node]
        if not facts:
            meta = self.store.nodes.get(node)
            if meta is not None:
                facts.append(f"{node} ({meta.type}), seen {meta.mentions}x")
            for edge in self.store.semantic_neighborhood(node)[: self.max_facts_per_node]:
                facts.append(f"{edge.source} --{edge.rel}--> {edge.target} (observed {edge.count}x)")
        return ContextBundle(node=node, probability=probability, facts=facts)

    # --- anticipatory path ---------------------------------------------------

    def prefetch(self, predictions: list[Prediction]) -> dict[str, ContextBundle]:
        """Build bundles for predicted states, within budget. Replaces the cache."""
        # Anything still in the cache from the previous round was a wasted fetch.
        self.stats.wasted_bundles += len(self._cache)
        self._cache = {}
        eligible = [p for p in predictions if p.probability >= self.min_probability]
        total_p = sum(p.probability for p in eligible) or 1.0
        for pred in eligible:
            bundle = self.build_bundle(pred.node, pred.probability)
            node_budget = int(self.token_budget * (pred.probability / total_p))
            spent, kept = 0, []
            for fact in bundle.facts:
                cost = estimate_tokens(fact)
                if spent + cost > node_budget and kept:
                    break
                kept.append(fact)
                spent += cost
            bundle.facts = kept
            self._cache[pred.node] = bundle
            self.stats.prefetched_bundles += 1
        return dict(self._cache)

    def consume(self, node: str) -> tuple[ContextBundle, bool]:
        """Retrieve context for the state that actually arrived.

        Returns (bundle, was_prefetched). A hit costs ~0 latency; a miss
        falls back to a blocking reactive build.
        """
        bundle = self._cache.pop(node, None)
        if bundle is not None:
            self.stats.hits += 1
            return bundle, True
        self.stats.misses += 1
        return self.build_bundle(node), False
