"""What a Markov "state" is.

In v8 the state space is NOT a hand-written ontology — it is *induced from the
training issues* (see `datasets.induce_ontology`) plus a fixed handful of
activity states derived from agent tool calls. So this module only needs the
small vocabulary types the rest of the system passes around; the big fixed
v1 `CODING_ONTOLOGY` that the original `kgmm/ontology.py` carried is unused in
v8 and omitted here.
"""

from __future__ import annotations

from dataclasses import dataclass

NodeType = str  # "technology" | "problem" | "resolution" | "concept" | "activity"

# Primary-node selection priority: where the agent *is* is best described by
# the problem it's in, then the fix being applied, then the tech involved.
# "activity" states come from observed tool usage (e.g. running tests) and rank
# last so they never override an explicit problem. Used by Extraction.primary.
PRIMARY_PRIORITY: dict[NodeType, int] = {
    "problem": 0,
    "resolution": 1,
    "technology": 2,
    "concept": 3,
    "activity": 4,
}


@dataclass(frozen=True)
class OntologyNode:
    name: str
    type: NodeType
    aliases: tuple[str, ...] = ()
