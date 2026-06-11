"""Entity + relationship extraction.

Two interchangeable extractors:

- ``RuleBasedExtractor`` — matches messages against the fixed ontology's
  aliases. Deterministic, zero-latency, zero-cost. The v1 default; with a
  closed ~55-node state space this is also the most *consistent* option,
  which matters more than recall for transition learning.

- ``LLMExtractor`` — the brief's extraction-prompt pattern against a small
  fast model (claude-haiku). Optional: requires the ``anthropic`` package
  and ``ANTHROPIC_API_KEY``. Use for v2 / open extraction.
"""

from __future__ import annotations

# import json  # COMMENTED OUT (not in tested v3): only used by LLMExtractor below
import re
from dataclasses import dataclass, field

from kgmm.ontology import CODING_ONTOLOGY, PRIMARY_PRIORITY, OntologyNode


@dataclass(frozen=True)
class Entity:
    name: str
    type: str
    confidence: float = 1.0


@dataclass(frozen=True)
class Relationship:
    source: str
    type: str
    target: str


@dataclass
class Extraction:
    entities: list[Entity] = field(default_factory=list)
    relationships: list[Relationship] = field(default_factory=list)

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
    """Match messages against ontology node names and aliases."""

    def __init__(self, ontology: tuple[OntologyNode, ...] = CODING_ONTOLOGY):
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
        entities = list(found.values())
        return Extraction(entities=entities, relationships=self._infer_edges(entities))

    @staticmethod
    def _infer_edges(entities: list[Entity]) -> list[Relationship]:
        """Co-occurrence heuristics for semantic edges.

        Deliberately conservative: only edge types with clear meaning
        (the brief's rule — no generic related_to).
        """
        problems = [e for e in entities if e.type == "problem"]
        resolutions = [e for e in entities if e.type == "resolution"]
        technologies = [e for e in entities if e.type == "technology"]
        edges = []
        for p in problems:
            for r in resolutions:
                edges.append(Relationship(p.name, "resolved_by", r.name))
            for t in technologies:
                edges.append(Relationship(p.name, "involves", t.name))
        return edges


# --- COMMENTED OUT (not in tested v3): Anthropic-based open extraction, superseded by kgmm/llm_extraction.py (HybridExtractor, tested in v3) ---
# EXTRACTION_PROMPT = """\
# Extract entities and relationships from this message.
#
# Return JSON only:
# {{
#   "entities": [
#     {{"name": "...", "type": "technology|problem|resolution|concept", "confidence": 0.0}}
#   ],
#   "relationships": [
#     {{"source": "...", "type": "resolved_by|caused_by|requires|uses|part_of", "target": "..."}}
#   ]
# }}
#
# Message: {message}
#
# Rules:
# - Entity names should be specific but reusable (e.g. "celery_tasks" not "celery task retry infinite loop")
# - Use lowercase snake_case names
# - Only extract entities with confidence > 0.7
# - Only extract relationships with clear semantic meaning
# - Do not extract generic filler entities
# """
#
#
# class LLMExtractor:
#     """Open extraction via a small fast model. Requires `anthropic` + API key."""
#
#     def __init__(self, model: str = "claude-haiku-4-5-20251001"):
#         import anthropic  # deferred so the core package stays stdlib-only
#
#         self._client = anthropic.Anthropic()
#         self._model = model
#
#     def extract(self, message: str) -> Extraction:
#         response = self._client.messages.create(
#             model=self._model,
#             max_tokens=1024,
#             messages=[{"role": "user", "content": EXTRACTION_PROMPT.format(message=message)}],
#         )
#         text = response.content[0].text
#         # Tolerate fenced output
#         match = re.search(r"\{.*\}", text, re.DOTALL)
#         data = json.loads(match.group(0) if match else text)
#         entities = [
#             Entity(e["name"], e["type"], float(e.get("confidence", 1.0)))
#             for e in data.get("entities", [])
#             if float(e.get("confidence", 1.0)) > 0.7
#         ]
#         relationships = [
#             Relationship(r["source"], r["type"], r["target"])
#             for r in data.get("relationships", [])
#         ]
#         return Extraction(entities=entities, relationships=relationships)
