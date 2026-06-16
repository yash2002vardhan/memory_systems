"""Text -> Markov states.

v8 uses only the deterministic `RuleBasedExtractor`: it matches a message
against the names/aliases of an ontology that was *induced from the training
data* (so the ontology is passed in, not the fixed v1 default). The LLM-based
`LLMExtractor` / `HybridExtractor` from the main tree are not on v8's path and
are omitted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from v8.ontology import PRIMARY_PRIORITY, OntologyNode


@dataclass(frozen=True)
class Entity:
    name: str
    type: str
    confidence: float = 1.0


@dataclass
class Extraction:
    entities: list[Entity] = field(default_factory=list)

    @property
    def primary(self) -> Entity | None:
        """The single node representing the current Markov state.

        Priority: problem > resolution > technology > concept, then
        confidence, then longer (more specific) names.
        """
        if not self.entities:
            return None
        return min(
            self.entities,
            key=lambda e: (
                PRIMARY_PRIORITY.get(e.type, 99),
                -e.confidence,
                -len(e.name),
            ),
        )


def _alias_pattern(alias: str) -> re.Pattern[str]:
    # Word-ish boundaries that also work for aliases like "--fake" or "n+1".
    return re.compile(
        r"(?<![A-Za-z0-9])" + re.escape(alias) + r"(?![A-Za-z0-9])",
        re.IGNORECASE,
    )


class RuleBasedExtractor:
    """Match messages against ontology node names and aliases.

    Deterministic, zero-latency, zero-cost. With a closed state space this is
    also the most *consistent* option, which matters more than recall for
    transition learning. In v8 the ontology is always supplied (induced from
    train issues), so it is a required argument here.
    """

    def __init__(self, ontology: tuple[OntologyNode, ...]):
        self._patterns: list[tuple[OntologyNode, re.Pattern[str]]] = []
        for node in ontology:
            surfaces = {node.name, node.name.replace("_", " "), *node.aliases}
            for surface in surfaces:
                self._patterns.append((node, _alias_pattern(surface)))

    def extract(self, message: str) -> Extraction:
        found: dict[str, Entity] = {}
        for node, pattern in self._patterns:
            if node.name in found:
                continue
            if pattern.search(message):
                found[node.name] = Entity(node.name, node.type, confidence=0.9)
        return Extraction(entities=list(found.values()))
