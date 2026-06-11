"""KG-Markov Memory: anticipatory memory for multi-agent workflows.

A knowledge graph whose nodes double as Markov states. Transition edges
learned from session history let the system predict the next state and
prefetch its context before it is requested — turning blocking retrieval
at agent handoffs into cache hits.
"""

from kgmm.memory import Memory, UpdateResult
from kgmm.ontology import CODING_ONTOLOGY, OntologyNode
from kgmm.extraction import RuleBasedExtractor, Entity, Extraction
from kgmm.graph import GraphStore
from kgmm.transitions import TransitionModel
from kgmm.simulation import ForwardSimulator, Prediction
from kgmm.prefetch import PrefetchCoordinator, ContextBundle

__all__ = [
    "Memory",
    "UpdateResult",
    "CODING_ONTOLOGY",
    "OntologyNode",
    "RuleBasedExtractor",
    "Entity",
    "Extraction",
    "GraphStore",
    "TransitionModel",
    "ForwardSimulator",
    "Prediction",
    "PrefetchCoordinator",
    "ContextBundle",
]
