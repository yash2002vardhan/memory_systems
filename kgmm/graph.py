"""Unified graph store: one set of nodes, two edge types.

Semantic edges   → what is true        (migration_conflict --resolved_by--> fake_flag)
Transition edges → what tends to follow (django_models --leads_to(p=0.67)--> migration_conflict)

Transition edges are kept per scope: one scope per user plus a ``GLOBAL``
scope aggregating all users (the cold-start prior). Counts decay
exponentially over time so stale workflows fade.

This in-memory store (with JSON persistence) is the v1 backend. The same
interface maps directly onto Neo4j — nodes, typed relationships, and
count/probability/last_updated as edge properties — for the Graphiti-backed
v2.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field

GLOBAL = "__global__"

SECONDS_PER_DAY = 86_400.0


@dataclass
class Node:
    name: str
    type: str
    mentions: int = 0
    last_seen: float = 0.0


@dataclass
class SemanticEdge:
    source: str
    rel: str
    target: str
    count: int = 0
    last_seen: float = 0.0


@dataclass
class TransitionEdge:
    count: float = 0.0  # decayed observation count
    last_seen: float = 0.0

    def effective_count(self, now: float, decay_per_day: float) -> float:
        days = max(0.0, now - self.last_seen) / SECONDS_PER_DAY
        return self.count * math.exp(-decay_per_day * days)


class GraphStore:
    def __init__(self, decay_per_day: float = 0.01):
        self.decay_per_day = decay_per_day
        self.nodes: dict[str, Node] = {}
        self.semantic: dict[tuple[str, str, str], SemanticEdge] = {}
        # scope -> source -> target -> TransitionEdge
        self.transitions: dict[str, dict[str, dict[str, TransitionEdge]]] = {}
        self.session_counts: dict[str, int] = {}

    # --- nodes & semantic edges -------------------------------------------

    def upsert_node(self, name: str, type_: str, now: float | None = None) -> Node:
        now = time.time() if now is None else now
        node = self.nodes.get(name)
        if node is None:
            node = Node(name=name, type=type_)
            self.nodes[name] = node
        node.mentions += 1
        node.last_seen = now
        return node

    def add_semantic_edge(self, source: str, rel: str, target: str, now: float | None = None) -> None:
        now = time.time() if now is None else now
        key = (source, rel, target)
        edge = self.semantic.get(key)
        if edge is None:
            edge = SemanticEdge(source=source, rel=rel, target=target)
            self.semantic[key] = edge
        edge.count += 1
        edge.last_seen = now

    def semantic_neighborhood(self, node: str) -> list[SemanticEdge]:
        """All semantic edges touching a node, most-observed first."""
        edges = [e for e in self.semantic.values() if e.source == node or e.target == node]
        return sorted(edges, key=lambda e: -e.count)

    # --- transition edges ----------------------------------------------------

    def record_transition(self, scope: str, source: str, target: str, now: float | None = None) -> None:
        now = time.time() if now is None else now
        edge = (
            self.transitions.setdefault(scope, {})
            .setdefault(source, {})
            .setdefault(target, TransitionEdge())
        )
        # Fold accumulated decay into the stored count, then observe once more.
        edge.count = edge.effective_count(now, self.decay_per_day) + 1.0
        edge.last_seen = now

    def transition_counts(self, scope: str, source: str, now: float | None = None) -> dict[str, float]:
        now = time.time() if now is None else now
        out = self.transitions.get(scope, {}).get(source, {})
        return {
            target: edge.effective_count(now, self.decay_per_day)
            for target, edge in out.items()
        }

    def increment_session_count(self, user_id: str) -> None:
        self.session_counts[user_id] = self.session_counts.get(user_id, 0) + 1

    # --- persistence ----------------------------------------------------------

    def save(self, path: str) -> None:
        data = {
            "decay_per_day": self.decay_per_day,
            "nodes": [vars(n) for n in self.nodes.values()],
            "semantic": [vars(e) for e in self.semantic.values()],
            "transitions": {
                scope: {
                    source: {target: vars(edge) for target, edge in targets.items()}
                    for source, targets in sources.items()
                }
                for scope, sources in self.transitions.items()
            },
            "session_counts": self.session_counts,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "GraphStore":
        with open(path) as f:
            data = json.load(f)
        store = cls(decay_per_day=data["decay_per_day"])
        for n in data["nodes"]:
            store.nodes[n["name"]] = Node(**n)
        for e in data["semantic"]:
            store.semantic[(e["source"], e["rel"], e["target"])] = SemanticEdge(**e)
        for scope, sources in data["transitions"].items():
            store.transitions[scope] = {
                source: {target: TransitionEdge(**edge) for target, edge in targets.items()}
                for source, targets in sources.items()
            }
        store.session_counts = data["session_counts"]
        return store
