"""KG-Markov Memory: anticipatory memory for multi-agent workflows.

A knowledge graph whose nodes double as Markov states. Transition edges
learned from session history let the system predict the next state and
prefetch its context before it is requested — turning blocking retrieval
at agent handoffs into cache hits.
"""

# COMMENTED OUT (not in tested v3): Memory facade lives in kgmm/memory.py,
# which is inactive -- v3 drives the components below directly.
# from kgmm.memory import Memory, UpdateResult
from kgmm.ontology import CODING_ONTOLOGY, OntologyNode
from kgmm.extraction import RuleBasedExtractor, Entity, Extraction
from kgmm.graph import GraphStore
from kgmm.transitions import TransitionModel
from kgmm.simulation import ForwardSimulator, Prediction
from kgmm.prefetch import PrefetchCoordinator, ContextBundle

__all__ = [
    # "Memory",        # v1 facade -- commented out, not in tested v3
    # "UpdateResult",  # v1 facade -- commented out, not in tested v3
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
