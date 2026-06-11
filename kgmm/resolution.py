"""Entity resolution = Markov state normalization.

With the fixed v1 ontology the rule-based extractor already emits canonical
names, so the registry mostly passes through. It earns its keep with the
LLM extractor, where "migration conflict" / "migrations_failing" /
"conflicting_migrations" must collapse into one node — otherwise the state
space explodes and transition probabilities never stabilize.

The resolution threshold is the most important hyperparameter in the system:
too high → everything merges into coarse states; too low → node explosion.
"""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Callable, Sequence

Embedder = Callable[[str], Sequence[float]]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def string_similarity(a: str, b: str) -> float:
    """Embedding-free fallback: max of char-level ratio and token Jaccard."""
    a_norm, b_norm = a.replace("_", " ").lower(), b.replace("_", " ").lower()
    ratio = SequenceMatcher(None, a_norm, b_norm).ratio()
    tokens_a, tokens_b = set(a_norm.split()), set(b_norm.split())
    jaccard = len(tokens_a & tokens_b) / len(tokens_a | tokens_b) if tokens_a | tokens_b else 0.0
    return max(ratio, jaccard)


class EntityRegistry:
    """Maps candidate entity names onto canonical node names."""

    def __init__(
        self,
        threshold: float = 0.85,
        embedder: Embedder | None = None,
        seed_names: Sequence[str] = (),
    ):
        self.threshold = threshold
        self._embedder = embedder
        self._entries: dict[str, dict] = {}
        for name in seed_names:
            self._register(name)

    def _register(self, name: str) -> None:
        self._entries[name] = {
            "embedding": list(self._embedder(name)) if self._embedder else None,
            "count": 1,
        }

    def normalize(self, candidate: str) -> str:
        if candidate in self._entries:
            self._entries[candidate]["count"] += 1
            return candidate
        candidate_emb = list(self._embedder(candidate)) if self._embedder else None
        best_name, best_score = None, 0.0
        for existing, data in self._entries.items():
            if candidate_emb is not None and data["embedding"] is not None:
                score = cosine_similarity(candidate_emb, data["embedding"])
            else:
                score = string_similarity(candidate, existing)
            if score > best_score:
                best_name, best_score = existing, score
        if best_name is not None and best_score > self.threshold:
            self._entries[best_name]["count"] += 1
            return best_name
        self._register(candidate)
        return candidate

    def __len__(self) -> int:
        return len(self._entries)
