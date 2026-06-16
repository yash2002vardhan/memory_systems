"""One graph. Markov states, transition edges, and state->entity links live in
the same Neo4j database as Graphiti's content. (Unchanged from v7 — v8 only
changes the prefetch *breadth* policy in simulation.py, not retrieval.)

Three edge types on one store:
  (:State)-[:LEADS_TO {scope, count, last_seen}]->(:State)      what follows
  (:State)-[:LINKED_TO {score, last_verified, uses,             the bridge
            entity_count_at_link}]->(:Entity)
  (:Entity)-[:RELATES_TO {fact, ...}]->(:Entity)                what is true
                                                                 (Graphiti's)

Retrieval (GraphWalkFacts) is a graph walk: predicted state -> StateAnchor ->
the episodes it occurred in, ranked by similarity to the current task (v6
relevance floor), then the most task-similar STEPS within those episodes (v7
step granularity + rolling task vector). Text search is the final fallback.

Requires the `neo4j` package (present in .venv via graphiti-core).
"""

from __future__ import annotations

import math
from time import perf_counter

SECONDS_PER_DAY = 86_400.0


class UnifiedGraph:
    """Neo4j-backed transition store. Implements the storage surface the
    TransitionModel expects: record_transition, transition_counts,
    session_counts."""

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

    def wire_anchor(self, state: str, episode_name: str, group: str, now: float) -> None:
        """v5: record at WRITE time that this state occurred in this episode.

        Creates the bridge by observation instead of name-matching:
        (:StateAnchor)-[:OCCURRED_IN]->(:Episodic). Costs no LLM calls; the
        state sequence is already known when the episode is ingested.
        """
        with self.driver.session() as s:
            s.run(
                """
                MERGE (a:StateAnchor {name: $state, group_id: $g})
                WITH a MATCH (ep:Episodic {name: $ep, group_id: $g})
                MERGE (a)-[o:OCCURRED_IN]->(ep)
                ON CREATE SET o.count = 1, o.last_seen = $now
                ON MATCH SET o.count = o.count + 1, o.last_seen = $now
                """,
                state=state, ep=episode_name, g=group, now=now,
            )

    def set_episode_task_embedding(self, episode_name: str, group: str,
                                   embedding: list[float]) -> None:
        """v6: store the issue/task embedding on an episode so anchor retrieval
        can rank episodes by similarity to the CURRENT task, not just recency.
        Done once per episode at ingest; no extra cost at query time."""
        with self.driver.session() as s:
            s.run("MATCH (ep:Episodic {name: $ep, group_id: $g}) "
                  "SET ep.task_embedding = $emb",
                  ep=episode_name, g=group, emb=embedding)

    def add_step(self, episode_name: str, group: str, index: int,
                 text: str, embedding: list[float]) -> None:
        """v7: store one resolution step as its own retrievable unit.

        (:Episodic)-[:HAS_STEP]->(:Step {index, text, embedding}) — sub-episode
        granularity, so retrieval can return the specific past step that matches
        what the agent is doing now instead of the whole-issue blob. Idempotent
        (MERGE on episode+group+index)."""
        with self.driver.session() as s:
            s.run(
                """
                MATCH (ep:Episodic {name: $ep, group_id: $g})
                MERGE (st:Step {episode: $ep, group_id: $g, index: $i})
                SET st.text = $text, st.embedding = $emb
                MERGE (ep)-[:HAS_STEP]->(st)
                """,
                ep=episode_name, g=group, i=index, text=text, emb=embedding,
            )

    def wipe_markov_layer(self) -> None:
        """Reset ONLY the transition layer (State/Scope), keeping content,
        anchors, and steps. Required before a re-replay so prequentially learned
        test transitions from a prior round don't leak in."""
        with self.driver.session() as s:
            s.run("MATCH (n:State) DETACH DELETE n")
            s.run("MATCH (sc:Scope) DELETE sc")
        self.session_counts.clear()

    def close(self) -> None:
        self.driver.close()


class StateLinker:
    """Resolves a Markov state to its KG entity nodes, once, with safeguards.

    Link lifecycle: resolve by embedding similarity over Entity.name_embedding
    within the project's group -> persist as LINKED_TO only if score clears the
    threshold -> reuse from cache/db -> re-resolve when the group's entity
    population has grown >50% since the link was made. (This v4 name-similarity
    bridge is the SECOND retrieval path in GraphWalkFacts, used only when the
    primary anchor path returns nothing on-topic.)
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
    """The v8 fact_source (retrieval). Three paths, in order:

    1. v6/v7 anchors — episodes the predicted state occurred in, ranked by
       similarity to the current task, gated by a relevance floor; within the
       passing episodes, the most task-similar STEPS become the bundle content.
    2. v4 name-similarity links — for topic states with a clear entity match.
    3. Graphiti text search — the worst-case fallback (equals v3).
    """

    def __init__(self, graph: UnifiedGraph, linker: StateLinker,
                 graphiti=None, min_facts: int = 2, max_facts: int = 8,
                 min_similarity: float = 0.68):
        self.graph = graph
        self.linker = linker
        self.graphiti = graphiti  # optional fallback client
        self.min_facts = min_facts
        self.max_facts = max_facts
        # v6 relevance floor, in Neo4j's NORMALIZED cosine space (= (raw+1)/2,
        # so [0,1] not [-1,1]). Calibration: genuinely-related precedent ~0.80,
        # unrelated ~0.58-0.60; 0.68 sits in the gap. Only serve anchor content
        # when its best episode clears this; else fall through to semantic
        # search. Asserted, not swept — reported via floor_rejects.
        self.min_similarity = min_similarity
        self.group = ""
        self.issue = ""
        self.issue_vec: list[float] | None = None
        # v7: rolling step vector — tracks what the agent is doing NOW, where
        # issue_vec is frozen at session start. issue_vec keeps the v6 floor's
        # calibration (issue-vs-issue, same embedding type); step_vec ranks
        # steps within passing episodes (step-text-vs-step-text, type-matched).
        self.step_vec: list[float] | None = None
        self._embed_memo: dict[str, list[float]] = {}
        self.now = 0.0
        self.build_ms: list[float] = []
        self.embed_ms: list[float] = []
        self.stats = {"anchors": 0, "walks": 0, "fallbacks": 0,
                      "floor_rejects": 0, "with_steps": 0}

    def set_context(self, group: str, issue: str, now: float) -> None:
        self.group, self.issue, self.now = group, issue, now
        # v6: embed the current task ONCE per session, off the critical path.
        self.issue_vec = list(self.linker.embedder(issue[:500])) if issue.strip() else None
        self.step_vec = None  # new trajectory: no step signal yet

    def update_task(self, step_text: str) -> None:
        """v7: refresh the rolling step vector from the agent's latest output.

        Called once per handoff during prefetch — off the critical path (on a
        miss, the cold build reuses the vector computed at the previous step).
        """
        text = " ".join(step_text.split())[:400]
        if not text:
            return
        if text in self._embed_memo:
            self.step_vec = self._embed_memo[text]
            return
        t0 = perf_counter()
        self.step_vec = list(self.linker.embedder(text))
        self.embed_ms.append((perf_counter() - t0) * 1000)
        if len(self._embed_memo) < 2000:
            self._embed_memo[text] = self.step_vec

    def _anchor_facts(self, state: str) -> tuple[list[str], float]:
        """v6/v7 bridge: episodes ranked by issue similarity (the calibrated
        floor signal), then the most step_vec-similar STEPS within the passing
        episodes become the bundle's primary content. Whole-episode text is
        only used when a graph has no Step nodes (pre-v7 ingest).
        Returns (facts, top_episode_similarity)."""
        svec = self.step_vec or self.issue_vec
        with self.graph.driver.session() as s:
            rows = s.run(
                """
                MATCH (a:StateAnchor {name: $state, group_id: $g})
                      -[o:OCCURRED_IN]->(ep:Episodic)
                WITH ep, o, (CASE
                    WHEN $vec IS NOT NULL AND ep.task_embedding IS NOT NULL
                    THEN vector.similarity.cosine(ep.task_embedding, $vec)
                    ELSE 0.0 END) AS sim
                ORDER BY sim DESC, o.last_seen DESC LIMIT 3
                OPTIONAL MATCH (ep)-[:HAS_STEP]->(st:Step)
                WITH ep, sim, st, (CASE
                    WHEN st IS NOT NULL AND $svec IS NOT NULL AND st.embedding IS NOT NULL
                    THEN vector.similarity.cosine(st.embedding, $svec)
                    ELSE -1.0 END) AS ssim
                ORDER BY ssim DESC
                WITH ep, sim, collect({text: st.text, ssim: ssim}) AS steps
                OPTIONAL MATCH (ep)-[:MENTIONS]->(:Entity)-[r:RELATES_TO]-(:Entity)
                WHERE r.group_id = $g AND r.fact IS NOT NULL
                WITH ep, sim, steps, collect(DISTINCT r.fact)[..$k] AS facts
                RETURN ep.content AS content, sim, steps, facts ORDER BY sim DESC
                """,
                state=state, g=self.group, vec=self.issue_vec, svec=svec,
                k=self.max_facts,
            ).data()
        # v7: globally rank steps across the passing episodes; the 3 most
        # step-similar past steps are the bundle's most specific content
        candidate_steps = [st for row in rows for st in row["steps"]
                           if st["text"] and st["ssim"] >= 0]
        candidate_steps.sort(key=lambda st: -st["ssim"])
        facts: list[str] = ["past step: " + " ".join(st["text"].split())[:250]
                            for st in candidate_steps[:3]]
        for row in rows:
            if not facts and row["content"]:  # pre-v7 graph: episode blob fallback
                facts.append("episode: " + " ".join(row["content"].split())[:300])
            facts.extend(row["facts"] or [])
        top_sim = rows[0]["sim"] if rows else 0.0
        return list(dict.fromkeys(facts))[: self.max_facts], top_sim

    def __call__(self, state: str) -> list[str]:
        t0 = perf_counter()
        # bridge 1 (v6): state anchors, task-similarity ranked + relevance floor.
        # If the best anchored episode isn't actually on-topic, don't inject it —
        # fall through to semantic retrieval rather than confident-but-irrelevant.
        facts, top_sim = self._anchor_facts(state)
        relevant = self.issue_vec is None or top_sim >= self.min_similarity
        if len(facts) >= self.min_facts and relevant:
            self.stats["anchors"] += 1
            if any(f.startswith("past step:") for f in facts):
                self.stats["with_steps"] += 1
            self.build_ms.append((perf_counter() - t0) * 1000)
            return facts
        if len(facts) >= self.min_facts:
            self.stats["floor_rejects"] += 1  # anchor existed but off-topic
        facts = []
        # bridge 2 (v4): name-similarity links — works for topic states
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
