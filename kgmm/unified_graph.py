"""v4: one graph. Markov states, transition edges, and state->entity links
live in the same Neo4j database as Graphiti's content.

Three edge types on one store:
  (:State)-[:LEADS_TO {scope, count, last_seen}]->(:State)      what follows
  (:State)-[:LINKED_TO {score, last_verified, uses,             the bridge
            entity_count_at_link}]->(:Entity)
  (:Entity)-[:RELATES_TO {fact, ...}]->(:Entity)                what is true
                                                                 (Graphiti's)

Retrieval is a graph walk: predicted state -> LINKED_TO -> harvest the
RELATES_TO facts around the linked entities. No embedding call, no text
search on the hot path. Safeguards on links: only persisted above a
confidence threshold, scored, and re-resolved when the project's entity
population has grown substantially since linking. Text search remains the
fallback whenever links are missing or thin.

Requires the `neo4j` package (present in .venv via graphiti-core).
"""

from __future__ import annotations

import math
from time import perf_counter

SECONDS_PER_DAY = 86_400.0


class UnifiedGraph:
    """Neo4j-backed transition store, drop-in for GraphStore's transition
    surface (TransitionModel and PrefetchCoordinator work unchanged)."""

    def __init__(self, uri: str, user: str, password: str, decay_per_day: float = 0.01):
        from neo4j import GraphDatabase

        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.decay_per_day = decay_per_day
        # in-memory mirror of (:Scope {name, sessions}) for TransitionModel
        self.session_counts: dict[str, int] = {}
        with self.driver.session() as s:
            s.run("CREATE INDEX state_name IF NOT EXISTS FOR (n:State) ON (n.name)")
            for rec in s.run("MATCH (sc:Scope) RETURN sc.name AS n, sc.sessions AS c"):
                self.session_counts[rec["n"]] = rec["c"]
        # PrefetchCoordinator fallback surface (content comes from fact_source)
        self.nodes: dict = {}

    def semantic_neighborhood(self, node: str) -> list:
        return []

    def record_transition(self, scope: str, source: str, target: str, now: float) -> None:
        with self.driver.session() as s:
            s.run(
                """
                MERGE (a:State {name: $src}) MERGE (b:State {name: $dst})
                MERGE (a)-[r:LEADS_TO {scope: $scope}]->(b)
                ON CREATE SET r.count = 1.0, r.last_seen = $now
                ON MATCH SET
                  r.count = r.count * exp(-$decay * ($now - r.last_seen) / 86400.0) + 1.0,
                  r.last_seen = $now
                """,
                src=source, dst=target, scope=scope, now=now, decay=self.decay_per_day,
            )

    def transition_counts(self, scope: str, source: str, now: float) -> dict[str, float]:
        with self.driver.session() as s:
            records = s.run(
                """
                MATCH (a:State {name: $src})-[r:LEADS_TO {scope: $scope}]->(b:State)
                RETURN b.name AS target,
                       r.count * exp(-$decay * ($now - r.last_seen) / 86400.0) AS c
                """,
                src=source, scope=scope, now=now, decay=self.decay_per_day,
            )
            return {rec["target"]: rec["c"] for rec in records}

    def increment_session_count(self, scope: str) -> None:
        self.session_counts[scope] = self.session_counts.get(scope, 0) + 1
        with self.driver.session() as s:
            s.run("MERGE (sc:Scope {name: $n}) SET sc.sessions = $c",
                  n=scope, c=self.session_counts[scope])

    def wipe_markov_layer(self) -> None:
        with self.driver.session() as s:
            s.run("MATCH (n:State) DETACH DELETE n")
            s.run("MATCH (sc:Scope) DELETE sc")
        self.session_counts.clear()

    def close(self) -> None:
        self.driver.close()


class StateLinker:
    """Resolves a Markov state to its KG entity nodes, once, with safeguards.

    Link lifecycle: resolve by embedding similarity over Entity.name_embedding
    within the project's group -> persist as LINKED_TO only if score clears
    the threshold -> reuse from cache/db -> re-resolve when the group's entity
    population has grown >50% since the link was made (the graph learned new
    things; the old best match may no longer be the best).
    """

    def __init__(self, graph: UnifiedGraph, embedder, threshold: float = 0.75,
                 max_links: int = 2):
        self.graph = graph
        self.embedder = embedder  # callable: str -> vector
        self.threshold = threshold
        self.max_links = max_links
        self._cache: dict[tuple[str, str], list[dict]] = {}
        self._dim: int | None = None  # Graphiti truncates embeddings (e.g. 1024)
        self.stats = {"resolved": 0, "reused": 0, "relinked": 0, "unlinkable": 0}

    def _entity_count(self, s, group: str) -> int:
        return s.run("MATCH (e:Entity {group_id: $g}) RETURN count(e) AS c",
                     g=group).single()["c"]

    def links(self, state: str, group: str, now: float) -> list[dict]:
        key = (state, group)
        if key in self._cache:
            return self._cache[key]
        with self.graph.driver.session() as s:
            existing = s.run(
                """
                MATCH (st:State {name: $state})-[l:LINKED_TO {group_id: $g}]->(e:Entity)
                RETURN e.uuid AS uuid, e.name AS name, e.summary AS summary,
                       l.score AS score, l.entity_count_at_link AS n_at_link
                ORDER BY l.score DESC
                """,
                state=state, g=group,
            ).data()
            if existing:
                # staleness check: re-resolve if the group grew substantially
                if self._entity_count(s, group) <= 1.5 * (existing[0]["n_at_link"] or 1):
                    s.run("""MATCH (:State {name: $state})-[l:LINKED_TO {group_id: $g}]->()
                             SET l.uses = coalesce(l.uses, 0) + 1, l.last_verified = $now""",
                          state=state, g=group, now=now)
                    self.stats["reused"] += 1
                    self._cache[key] = existing
                    return existing
                self.stats["relinked"] += 1
                s.run("MATCH (:State {name: $state})-[l:LINKED_TO {group_id: $g}]->() DELETE l",
                      state=state, g=group)
            links = self._resolve(s, state, group, now)
            self._cache[key] = links
            return links

    def _resolve(self, s, state: str, group: str, now: float) -> list[dict]:
        if self._dim is None:
            rec = s.run("MATCH (e:Entity) WHERE e.name_embedding IS NOT NULL "
                        "RETURN size(e.name_embedding) AS d LIMIT 1").single()
            self._dim = rec["d"] if rec else 0
        vector = list(self.embedder(state.replace("_", " ")))
        if self._dim:
            vector = vector[: self._dim]  # match Graphiti's truncated dim
            # cosine is scale-invariant, so truncation without renorm is fine
        candidates = s.run(
            """
            MATCH (e:Entity {group_id: $g})
            WITH e, vector.similarity.cosine(e.name_embedding, $vec) AS score
            WHERE score >= $threshold
            RETURN e.uuid AS uuid, e.name AS name, e.summary AS summary, score
            ORDER BY score DESC LIMIT $k
            """,
            g=group, vec=vector, threshold=self.threshold, k=self.max_links,
        ).data()
        if not candidates:
            self.stats["unlinkable"] += 1
            return []
        n_entities = self._entity_count(s, group)
        for c in candidates:
            s.run(
                """
                MERGE (st:State {name: $state})
                WITH st MATCH (e:Entity {uuid: $uuid})
                MERGE (st)-[l:LINKED_TO {group_id: $g}]->(e)
                SET l.score = $score, l.last_verified = $now, l.uses = 1,
                    l.entity_count_at_link = $n
                """,
                state=state, uuid=c["uuid"], g=group, score=c["score"],
                now=now, n=n_entities,
            )
        self.stats["resolved"] += 1
        return candidates


class GraphWalkFacts:
    """v4 fact_source: linked-entity graph walk; text search only as fallback.

    Per state: follow LINKED_TO to the entity hubs, harvest the fact sentences
    on their RELATES_TO edges (newest first) plus the hub summaries. If no
    link or the neighborhood is thin, fall back to Graphiti text search
    (the v3 path), so the worst case equals v3.
    """

    def __init__(self, graph: UnifiedGraph, linker: StateLinker,
                 graphiti=None, min_facts: int = 2, max_facts: int = 8):
        self.graph = graph
        self.linker = linker
        self.graphiti = graphiti  # optional fallback client
        self.min_facts = min_facts
        self.max_facts = max_facts
        self.group = ""
        self.issue = ""
        self.now = 0.0
        self.build_ms: list[float] = []
        self.stats = {"walks": 0, "fallbacks": 0}

    def set_context(self, group: str, issue: str, now: float) -> None:
        self.group, self.issue, self.now = group, issue, now

    def __call__(self, state: str) -> list[str]:
        t0 = perf_counter()
        facts: list[str] = []
        for link in self.linker.links(state, self.group, self.now):
            if link.get("summary"):
                facts.append(f"{link['name']}: {link['summary']}")
            with self.graph.driver.session() as s:
                rows = s.run(
                    """
                    MATCH (e:Entity {uuid: $uuid})-[r:RELATES_TO]-(:Entity)
                    WHERE r.group_id = $g AND r.fact IS NOT NULL
                    RETURN r.fact AS fact ORDER BY r.created_at DESC LIMIT $k
                    """,
                    uuid=link["uuid"], g=self.group, k=self.max_facts,
                ).data()
            facts.extend(row["fact"] for row in rows)
        facts = list(dict.fromkeys(facts))[: self.max_facts]
        if len(facts) >= self.min_facts:
            self.stats["walks"] += 1
        elif self.graphiti is not None:
            self.stats["fallbacks"] += 1
            import asyncio
            query = f"{state.replace('_', ' ')} — {self.issue[:250]}"
            results = asyncio.get_event_loop().run_until_complete(
                self.graphiti.search(query, group_ids=[self.group], num_results=self.max_facts))
            facts = [e.fact for e in results if getattr(e, "fact", None)]
        self.build_ms.append((perf_counter() - t0) * 1000)
        return facts
