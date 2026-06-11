# ============================================================================
# COMMENTED OUT -- NOT PART OF THE TESTED V3 SYSTEM
# v1 facade (Memory.update/end_session). The tested v3 stack drives the
# components directly (see eval/v3/pipeline_e2e.py); this wrapper was only
# used by the v1 demo and its tests.
# Kept for reference; uncomment to restore.
# ============================================================================

# """The Memory facade — the whole system behind two calls.
#
#     memory = Memory()
#     result = memory.update("celery tasks are hanging")   # retrieve + learn + prefetch
#     result.context        # context for the *current* state (hit if predicted)
#     result.predictions    # where the user/agent is likely headed next
#     memory.end_session()  # write the session's transitions back to the graph
#
# ``update`` does three things in order:
# 1. **Resolve now** — extract entities, pick the primary node (current Markov
#    state), and retrieve its context — served from the prefetch cache when
#    the previous step's prediction was right.
# 2. **Record** — upsert nodes/semantic edges, extend the session sequence.
# 3. **Anticipate** — forward-walk transition edges and prefetch context for
#    the top-k predicted next states, ready before the next message arrives.
# """
#
# from __future__ import annotations
#
# import time
# from dataclasses import dataclass, field
#
# from kgmm.extraction import Entity, Extraction, RuleBasedExtractor
# from kgmm.graph import GraphStore
# from kgmm.ontology import CODING_ONTOLOGY
# from kgmm.prefetch import ContextBundle, PrefetchCoordinator
# from kgmm.resolution import EntityRegistry
# from kgmm.simulation import ForwardSimulator, Prediction
# from kgmm.transitions import TransitionModel
#
#
# @dataclass
# class UpdateResult:
#     primary: str | None
#     entities: list[Entity]
#     context: ContextBundle | None
#     context_was_prefetched: bool
#     predictions: list[Prediction]
#     prefetched: dict[str, ContextBundle] = field(default_factory=dict)
#
#
# @dataclass
# class _Session:
#     sequence: list[str] = field(default_factory=list)
#     last_activity: float = 0.0
#
#
# class Memory:
#     def __init__(
#         self,
#         store: GraphStore | None = None,
#         extractor=None,
#         registry: EntityRegistry | None = None,
#         session_gap_minutes: float = 30.0,
#         top_k: int = 3,
#         prefetch_min_probability: float = 0.4,
#         prefetch_token_budget: int = 2000,
#         prediction_depth: int = 1,
#     ):
#         self.store = store or GraphStore()
#         self.extractor = extractor or RuleBasedExtractor()
#         self.registry = registry or EntityRegistry(
#             seed_names=[n.name for n in CODING_ONTOLOGY]
#         )
#         self.transitions = TransitionModel(self.store)
#         self.simulator = ForwardSimulator(self.transitions)
#         self.prefetcher = PrefetchCoordinator(
#             self.store,
#             token_budget=prefetch_token_budget,
#             min_probability=prefetch_min_probability,
#         )
#         self.session_gap_seconds = session_gap_minutes * 60.0
#         self.top_k = top_k
#         self.prediction_depth = prediction_depth
#         self._sessions: dict[str, _Session] = {}
#
#     # --- core API -------------------------------------------------------------
#
#     def update(self, message: str, user_id: str = "default", now: float | None = None) -> UpdateResult:
#         now = time.time() if now is None else now
#         session = self._sessions.get(user_id)
#         if session and session.sequence and now - session.last_activity > self.session_gap_seconds:
#             self.end_session(user_id, now=session.last_activity)
#             session = None
#         if session is None:
#             session = self._sessions[user_id] = _Session()
#         session.last_activity = now
#
#         extraction = self._extract_resolved(message)
#         for entity in extraction.entities:
#             self.store.upsert_node(entity.name, entity.type, now=now)
#         for rel in extraction.relationships:
#             self.store.add_semantic_edge(rel.source, rel.type, rel.target, now=now)
#
#         primary_entity = extraction.primary
#         if primary_entity is None:
#             return UpdateResult(None, [], None, False, [], {})
#         primary = primary_entity.name
#
#         context, was_prefetched = self.prefetcher.consume(primary)
#         session.sequence.append(primary)
#
#         predictions = self.simulator.predict(
#             user_id,
#             primary,
#             k=self.top_k,
#             min_probability=self.prefetcher.min_probability,
#             depth=self.prediction_depth,
#             now=now,
#         )
#         prefetched = self.prefetcher.prefetch(predictions)
#         return UpdateResult(
#             primary=primary,
#             entities=extraction.entities,
#             context=context,
#             context_was_prefetched=was_prefetched,
#             predictions=predictions,
#             prefetched=prefetched,
#         )
#
#     def prefetched_context(self, user_id: str = "default") -> dict[str, ContextBundle]:
#         """Bundles currently parked for the predicted next states."""
#         return dict(self.prefetcher._cache)
#
#     def end_session(self, user_id: str = "default", now: float | None = None) -> int:
#         """Close the session and write its transitions. Returns edges recorded."""
#         session = self._sessions.pop(user_id, None)
#         if session is None or len(session.sequence) < 2:
#             return 0
#         return self.transitions.process_session(user_id, session.sequence, now=now)
#
#     # --- helpers ---------------------------------------------------------------
#
#     def _extract_resolved(self, message: str) -> Extraction:
#         raw = self.extractor.extract(message)
#         entities = [
#             Entity(self.registry.normalize(e.name), e.type, e.confidence)
#             for e in raw.entities
#         ]
#         # Dedup after normalization (two surface forms may merge to one node).
#         seen: dict[str, Entity] = {}
#         for e in entities:
#             if e.name not in seen or e.confidence > seen[e.name].confidence:
#                 seen[e.name] = e
#         name_map = {old.name: new.name for old, new in zip(raw.entities, entities)}
#         relationships = [
#             type(r)(name_map.get(r.source, r.source), r.type, name_map.get(r.target, r.target))
#             for r in raw.relationships
#         ]
#         return Extraction(entities=list(seen.values()), relationships=relationships)
