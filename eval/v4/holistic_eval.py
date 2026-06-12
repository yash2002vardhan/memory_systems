"""v4 holistic evaluation: latency + tokens + blind-judged token quality,
kgmm-v4 vs Supermemory, on two public agent datasets (SWE-smith, OpenHands).

v4 configuration under test:
- one Neo4j graph: Graphiti content + State nodes + LEADS_TO transitions
  + LINKED_TO state->entity bridges (kgmm/unified_graph.py)
- retrieval by graph walk from linked entities (text search only as fallback)
- adaptive prefetch breadth: entropy-sized k, max 3 (v8; v4-v7 used a
  cumulative-coverage cut — see eval/v4/breadth_sweep.py for the sweep)
- 1536-dim embeddings end to end

Phases (run in order):
  --wipe-neo4j                      clean slate
  --ingest {swe,oh}                 Graphiti episodes + Supermemory docs (train split)
  --build {swe,oh}                  transitions into Neo4j + pre-warm state links
  --latency {swe,oh} [--max-queries 150]
  --quality {swe,oh} [--samples 40]
  --judge {swe,oh}                  TWO blind judges: claude sonnet + gpt-4.1-mini
  --report                          the holistic table
  --cleanup                         wipe Neo4j + delete all Supermemory docs
"""

import argparse
import asyncio
import json
import random
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kgmm.extraction import RuleBasedExtractor
from kgmm.llm_extraction import OpenAIEmbedder
from kgmm.prefetch import PrefetchCoordinator, estimate_tokens
from kgmm.simulation import ForwardSimulator
from kgmm.transitions import TransitionModel, dedup_consecutive
from kgmm.unified_graph import UnifiedGraph, StateLinker, GraphWalkFacts
from eval.v1.supermemory_compare import api_key, sm_request, response_text, percentile
from eval.v1.swe_eval import induce_ontology
from eval.v1.quality_eval import JUDGE_PROMPT
from eval.v2.graphiti_v2 import make_graphiti, group_id, NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD

DATA_DIR = Path(__file__).parents[1] / "data"
EPOCH_TS = 1_780_000_000.0
DATASETS = ("swe", "oh")


# --- dataset adapters (both -> {repo, states, texts, issue}) -------------------

def load_dataset(ds: str):
    if ds == "swe":
        from eval.v1.swe_eval import load_trajectories
        train, test = load_trajectories()
    else:
        from eval.v3.openhands_eval import load_split, sequence, mapped_state
        raw_train, raw_test = load_split()
        extractor = RuleBasedExtractor(induce_ontology([t["issue"] for t in raw_train]))

        def adapt(t):
            return {"repo": t["repo"], "states": sequence(t, mapped_state, extractor),
                    "texts": [s["text"] for s in t["steps"]], "issue": t["issue"]}

        train, test = [adapt(t) for t in raw_train], [adapt(t) for t in raw_test]
    train = [t for t in train if len(dedup_consecutive(t["states"])) >= 4]
    test = [t for t in test if len(dedup_consecutive(t["states"])) >= 4]
    return train, test


def graph_group(ds: str, repo: str) -> str:
    return group_id(f"{ds}-{repo}")


def sm_container(ds: str, repo: str) -> str:
    return (f"h{ds}-" + re.sub(r"[^A-Za-z0-9_.-]", "-", repo))[:100]


def scope(ds: str, repo: str) -> str:
    return f"{ds}:{repo}"


class ScopedTransitionModel(TransitionModel):
    """TransitionModel with a per-dataset global scope (datasets must not
    share a cold-start prior when they coexist in one database)."""

    def __init__(self, store, global_scope: str):
        super().__init__(store)
        self.global_scope = global_scope

    def process_session(self, user_id, node_sequence, now=None):
        seq = dedup_consecutive(node_sequence)
        for src, dst in zip(seq, seq[1:]):
            self.store.record_transition(user_id, src, dst, now=now)
            self.store.record_transition(self.global_scope, src, dst, now=now)
        self.store.increment_session_count(user_id)
        return max(0, len(seq) - 1)

    def probabilities(self, user_id, source, now=None):
        sessions = self.store.session_counts.get(user_id, 0)
        lam = min(1.0, sessions / self.personal_full_weight_sessions)
        p_u = self._distribution(user_id, source, now)
        p_g = self._distribution(self.global_scope, source, now)
        targets = set(p_u) | set(p_g)
        blended = {t: lam * p_u.get(t, 0) + (1 - lam) * p_g.get(t, 0) for t in targets}
        total = sum(blended.values())
        return {t: p / total for t, p in blended.items()} if total > 0 else {}


def open_graph() -> UnifiedGraph:
    return UnifiedGraph(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)


# --- phases ----------------------------------------------------------------------

def wipe_neo4j() -> None:
    g = open_graph()
    with g.driver.session() as s:
        while True:
            deleted = s.run(
                "MATCH (n) WITH n LIMIT 5000 DETACH DELETE n RETURN count(n) AS c"
            ).single()["c"]
            if deleted == 0:
                break
    g.close()
    print("neo4j wiped")


def ingest(ds: str, max_episodes: int = 60) -> None:
    from graphiti_core.nodes import EpisodeType

    train, test = load_dataset(ds)
    key = api_key()
    test_repos = {t["repo"] for t in test[:15]}
    chosen = [t for t in train if t["repo"] in test_repos][:max_episodes]
    # auto-resume: the candidate list is deterministic, so episodes already
    # stored (e.g. before a quota failure) are simply skipped by count
    probe = open_graph()
    with probe.driver.session() as s:
        done = s.run("MATCH (e:Episodic) WHERE e.group_id STARTS WITH $p "
                     "RETURN count(e) AS c", p=f"{ds}-").single()["c"]
    probe.close()
    chosen = list(enumerate(chosen))[done:]
    print(f"[{ds}] graphiti: {len(chosen)} episodes to ingest "
          f"({done} already stored); supermemory: {len(train)} docs")

    anchor_graph = open_graph()
    anchor_embedder = OpenAIEmbedder()

    async def graphiti_run():
        g = make_graphiti()
        await g.build_indices_and_constraints()
        for i, t in chosen:
            steps = [s for s in t["texts"] if s][:6]
            body = (f"Issue in {t['repo']}:\n{t['issue'][:800]}\n\n"
                    "How the agent resolved it:\n" + "\n".join(f"- {s[:200]}" for s in steps))
            await g.add_episode(
                name=f"{ds}-{i}", episode_body=body, source=EpisodeType.text,
                source_description=f"{ds} trajectory",
                reference_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
                group_id=graph_group(ds, t["repo"]))
            # v5: wire state anchors at write time — the trajectory's states
            # are known NOW, so the bridge is recorded, not guessed later
            grp = graph_group(ds, t["repo"])
            for state in dict.fromkeys(t["states"]):
                anchor_graph.wire_anchor(state, f"{ds}-{i}", grp, now=EPOCH_TS + i)
            # v6: store this episode's task embedding for similarity ranking
            if t["issue"].strip():
                anchor_graph.set_episode_task_embedding(
                    f"{ds}-{i}", grp, list(anchor_embedder(t["issue"][:500])))
            # v7: store each resolution step as its own retrievable unit
            for j, step_text in enumerate(steps):
                anchor_graph.add_step(f"{ds}-{i}", grp, j, step_text[:400],
                                      list(anchor_embedder(step_text[:400])))
            if (i + 1) % 10 == 0:
                print(f"  graphiti {i + 1}")
        await g.close()

    asyncio.get_event_loop().run_until_complete(graphiti_run())
    anchor_graph.close()
    uploaded = 0
    for t in train:
        if not t["issue"]:
            continue
        try:
            sm_request("/v3/documents", {
                "content": f"GitHub issue in {t['repo']}:\n{t['issue'][:8000]}",
                "containerTag": sm_container(ds, t["repo"]),
            }, key)
            uploaded += 1
        except RuntimeError as e:
            print(f"  SM skipped: {e}")
    print(f"[{ds}] ingest done ({uploaded} SM docs)")


def wire(ds: str, max_episodes: int = 60) -> None:
    """Backfill v5 anchors for already-ingested episodes (idempotent)."""
    train, test = load_dataset(ds)
    test_repos = {t["repo"] for t in test[:15]}
    chosen = [t for t in train if t["repo"] in test_repos][:max_episodes]
    graph = open_graph()
    wired = 0
    for i, t in enumerate(chosen):
        for state in dict.fromkeys(t["states"]):
            graph.wire_anchor(state, f"{ds}-{i}", graph_group(ds, t["repo"]),
                              now=EPOCH_TS + i)
            wired += 1
    with graph.driver.session() as s:
        anchors = s.run("MATCH (a:StateAnchor) WHERE a.group_id STARTS WITH $p "
                        "RETURN count(a) AS c", p=f"{ds}-").single()["c"]
    graph.close()
    print(f"[{ds}] wired {wired} anchor edges; {anchors} anchor nodes")


def wire_steps(ds: str, max_episodes: int = 60) -> None:
    """v7 backfill: add Step nodes to episodes ingested before v7 (idempotent).

    The candidate list is deterministic and matches ingest()'s, so episode
    names line up; only embedding calls are spent — no Graphiti re-extraction.
    Reusing the existing content graph also means v6-vs-v7 share identical
    content, isolating the retrieval-design change from ingestion variance."""
    train, test = load_dataset(ds)
    test_repos = {t["repo"] for t in test[:15]}
    chosen = [t for t in train if t["repo"] in test_repos][:max_episodes]
    graph = open_graph()
    embedder = OpenAIEmbedder()
    wired = 0
    for i, t in enumerate(chosen):
        grp = graph_group(ds, t["repo"])
        steps = [s for s in t["texts"] if s][:6]
        for j, step_text in enumerate(steps):
            graph.add_step(f"{ds}-{i}", grp, j, step_text[:400],
                           list(embedder(step_text[:400])))
            wired += 1
    with graph.driver.session() as s:
        count = s.run("MATCH (st:Step) WHERE st.group_id STARTS WITH $p "
                      "RETURN count(st) AS c", p=f"{ds}-").single()["c"]
    graph.close()
    print(f"[{ds}] wired {wired} steps this pass; {count} step nodes total")


def build(ds: str) -> None:
    train, test = load_dataset(ds)
    graph = open_graph()
    model = ScopedTransitionModel(graph, global_scope=f"{ds}:__global__")
    for i, t in enumerate(train):
        model.process_session(scope(ds, t["repo"]), t["states"], now=EPOCH_TS + i * 600)
    embedder = OpenAIEmbedder()
    linker = StateLinker(graph, lambda s: embedder(s), threshold=0.70)
    states = sorted({s for t in train for s in t["states"]})
    test_repos = sorted({t["repo"] for t in test[:15]})
    for repo in test_repos:
        for state in states:
            linker.links(state, graph_group(ds, repo), now=EPOCH_TS)
    print(f"[{ds}] transitions for {len(train)} sessions; "
          f"links pre-warmed for {len(states)} states x {len(test_repos)} repos; "
          f"linker stats: {linker.stats}")
    graph.close()


def make_kgmm(ds: str, graph: UnifiedGraph):
    model = ScopedTransitionModel(graph, global_scope=f"{ds}:__global__")
    simulator = ForwardSimulator(model)
    embedder = OpenAIEmbedder()
    linker = StateLinker(graph, lambda s: embedder(s), threshold=0.70)
    walker = GraphWalkFacts(graph, linker, graphiti=make_graphiti())
    prefetcher = PrefetchCoordinator(graph, min_probability=0.05, fact_source=walker)
    return model, simulator, walker, prefetcher


def sm_search(payload: dict, key: str, attempts: int = 5):
    """Search with hard backoff; returns (data, seconds) or (None, 0) if the
    API stays down — callers skip that handoff rather than killing the run."""
    for attempt in range(attempts):
        try:
            return sm_request("/v4/search", payload, key)
        except RuntimeError as e:
            if attempt == attempts - 1:
                print(f"  SM search giving up after {attempts} attempts: {e}")
                return None, 0.0
            time.sleep(3 * (attempt + 1))
    return None, 0.0


def replay(ds: str, max_handoffs: int, collect_samples: int = 0):
    """Shared replay: live SM search vs v4 prefetch at each test handoff."""
    key = api_key()
    train, test = load_dataset(ds)
    graph = open_graph()
    model, simulator, walker, prefetcher = make_kgmm(ds, graph)

    sm_lat, sm_tok, kg_lat, kg_tok = [], [], [], []
    kg_hits = handoffs = 0
    samples = []
    clock = EPOCH_TS + len(train) * 600
    for t in test:
        seq = dedup_consecutive(t["states"])
        texts = t["texts"]
        sc = scope(ds, t["repo"])
        walker.set_context(graph_group(ds, t["repo"]), t["issue"], now=clock)
        prefetcher.prefetch([])
        for i, state in enumerate(seq):
            step_text = (texts[i - 1] if 0 < i <= len(texts) else "") or t["issue"][:300]
            # v7: refresh the rolling step vector (off the critical path; both
            # systems condition on the same already-revealed step text)
            walker.update_task(step_text)
            if handoffs < max_handoffs and i + 1 < len(seq):
                data, seconds = sm_search({
                    "q": step_text[:500], "containerTag": sm_container(ds, t["repo"]),
                    "limit": 5,
                }, key)
                if data is None:
                    continue  # SM unreachable: skip handoff, keep arms paired
                handoffs += 1
                sm_lat.append(seconds * 1000)
                sm_text = response_text(data)
                sm_tok.append(estimate_tokens(sm_text))
                time.sleep(0.05)

                t0 = perf_counter()
                bundle, hit = prefetcher.consume(state)
                kg_lat.append((perf_counter() - t0) * 1000)
                kg_tok.append(bundle.token_estimate)
                kg_hits += hit
                if len(samples) < collect_samples:
                    nxt = [s for s in texts[i:i + 2] if s]
                    samples.append({
                        "repo": t["repo"], "issue": t["issue"][:600],
                        "current_state": state, "current_step": step_text[:400],
                        "actual_next": " | ".join(nxt)[:600] or seq[i + 1],
                        "sm_context": sm_text[:2000],
                        "kg_context": bundle.render()[:2000],
                    })
            # v8: entropy-sized breadth — wider when uncertain (sweep-validated)
            predictions = simulator.predict_entropy_adaptive(sc, state, max_k=3, now=clock)
            prefetcher.prefetch(predictions)
            if i + 1 < len(seq):
                graph.record_transition(sc, state, seq[i + 1], now=clock)
                graph.record_transition(f"{ds}:__global__", state, seq[i + 1], now=clock)
        graph.increment_session_count(sc)
        clock += 600
        if handoffs >= max_handoffs:
            break

    result = {
        "dataset": ds, "handoffs": handoffs,
        "sm_avg_ms": statistics.mean(sm_lat), "sm_p95_ms": percentile(sm_lat, 95),
        "sm_total_s": sum(sm_lat) / 1000, "sm_tokens": statistics.mean(sm_tok),
        "kg_avg_ms": statistics.mean(kg_lat), "kg_p95_ms": percentile(kg_lat, 95),
        "kg_total_s": sum(kg_lat) / 1000, "kg_tokens": statistics.mean(kg_tok),
        "hit_rate": kg_hits / handoffs,
        "bundles_built": prefetcher.stats.prefetched_bundles,
        "bundles_wasted": prefetcher.stats.wasted_bundles,
        "bundle_build_ms": statistics.mean(walker.build_ms) if walker.build_ms else 0,
        "anchors": walker.stats.get("anchors", 0),
        "walks": walker.stats["walks"], "fallbacks": walker.stats["fallbacks"],
        "floor_rejects": walker.stats.get("floor_rejects", 0),
        "with_steps": walker.stats.get("with_steps", 0),
        "embed_ms": statistics.mean(walker.embed_ms) if walker.embed_ms else 0,
    }
    graph.close()
    return result, samples


def latency(ds: str, max_queries: int) -> None:
    result, _ = replay(ds, max_queries)
    out = DATA_DIR / f"holistic_latency_{ds}.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def quality(ds: str, n_samples: int) -> None:
    _, samples = replay(ds, n_samples, collect_samples=n_samples)
    out = DATA_DIR / f"holistic_quality_{ds}.jsonl"
    with open(out, "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    print(f"[{ds}] {len(samples)} quality samples -> {out}")


# --- two blind judges -----------------------------------------------------------

def judge_claude(prompt: str) -> dict:
    result = subprocess.run(["claude", "-p", prompt, "--model", "sonnet"],
                            capture_output=True, text=True, timeout=120)
    text = result.stdout.strip()
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


def judge_openai(prompt: str) -> dict:
    from openai import OpenAI
    response = OpenAI().chat.completions.create(
        model="gpt-4.1-mini", response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt + "\nReply with JSON only."}],
        timeout=60)
    return json.loads(response.choices[0].message.content)


def judge(ds: str) -> None:
    samples = [json.loads(l) for l in open(DATA_DIR / f"holistic_quality_{ds}.jsonl")]
    rng = random.Random(42)
    verdicts = []
    for i, s in enumerate(samples):
        kg_first = rng.random() < 0.5
        prompt = JUDGE_PROMPT.format(
            issue=s["issue"], current_step=s["current_step"],
            actual_next=s["actual_next"],
            context_a=(s["kg_context"] if kg_first else s["sm_context"]) or "(empty)",
            context_b=(s["sm_context"] if kg_first else s["kg_context"]) or "(empty)")
        verdict = {"kg_tokens": estimate_tokens(s["kg_context"]),
                   "sm_tokens": estimate_tokens(s["sm_context"])}
        for name, fn in (("claude", judge_claude), ("openai", judge_openai)):
            try:
                payload = fn(prompt)
                verdict[f"kg_{name}"] = payload["score_a"] if kg_first else payload["score_b"]
                verdict[f"sm_{name}"] = payload["score_b"] if kg_first else payload["score_a"]
            except Exception as e:
                print(f"  sample {i} {name} judge failed: {e}")
        verdicts.append(verdict)
        print(f"  {i}: claude kg={verdict.get('kg_claude')} sm={verdict.get('sm_claude')} | "
              f"openai kg={verdict.get('kg_openai')} sm={verdict.get('sm_openai')}")
    out = DATA_DIR / f"holistic_verdicts_{ds}.jsonl"
    with open(out, "w") as f:
        for v in verdicts:
            f.write(json.dumps(v) + "\n")
    print(f"[{ds}] verdicts -> {out}")


# --- report -----------------------------------------------------------------------

def report() -> None:
    for ds in DATASETS:
        lat_file = DATA_DIR / f"holistic_latency_{ds}.json"
        ver_file = DATA_DIR / f"holistic_verdicts_{ds}.jsonl"
        if not lat_file.exists():
            continue
        r = json.loads(lat_file.read_text())
        name = "SWE-smith" if ds == "swe" else "OpenHands"
        print(f"\n================ {name} ================")
        print(f"{'':<28}{'supermemory':>14}{'kgmm v4':>12}")
        print(f"{'avg latency / handoff':<28}{r['sm_avg_ms']:>12.1f}ms{r['kg_avg_ms']:>10.3f}ms")
        print(f"{'p95 latency':<28}{r['sm_p95_ms']:>12.1f}ms{r['kg_p95_ms']:>10.3f}ms")
        print(f"{'total blocking':<28}{r['sm_total_s']:>12.2f}s{r['kg_total_s']:>10.4f}s")
        print(f"{'avg tokens injected':<28}{r['sm_tokens']:>14.0f}{r['kg_tokens']:>12.0f}")
        print(f"hit rate {r['hit_rate']:.1%} | bundle build avg {r['bundle_build_ms']:.0f}ms "
              f"| anchors {r.get('anchors', 0)} / walks {r['walks']} / fallbacks {r['fallbacks']}"
              f" / floor_rejects {r.get('floor_rejects', 0)} "
              f"| with_steps {r.get('with_steps', 0)} (embed avg {r.get('embed_ms', 0):.0f}ms, off-path) "
              f"| waste {r['bundles_wasted']}/{r['bundles_built']}"
              f" ({r['bundles_wasted'] / max(r['bundles_built'], 1):.0%})")
        if ver_file.exists():
            vs = [json.loads(l) for l in open(ver_file)]
            for j in ("claude", "openai"):
                pairs = [(v[f"kg_{j}"], v[f"sm_{j}"]) for v in vs if f"kg_{j}" in v]
                if not pairs:
                    continue
                kg, sm = [p[0] for p in pairs], [p[1] for p in pairs]
                kg_tok = sum(v["kg_tokens"] for v in vs) or 1
                sm_tok = sum(v["sm_tokens"] for v in vs) or 1
                wins_kg = sum(a > b for a, b in pairs)
                wins_sm = sum(b > a for a, b in pairs)
                print(f"quality[{j:>6}]: kgmm {statistics.mean(kg):.2f} vs sm {statistics.mean(sm):.2f} "
                      f"| wins {wins_kg}-{wins_sm} (ties {len(pairs) - wins_kg - wins_sm}) "
                      f"| per-100tok kgmm {100 * sum(kg) / kg_tok:.2f} vs sm {100 * sum(sm) / sm_tok:.2f}")


def cleanup() -> None:
    wipe_neo4j()
    key = api_key()
    deleted = 0
    while True:
        batch = sm_request("/v3/documents/list", {"limit": 100}, key)[0].get("memories", [])
        if not batch:
            break
        for doc in batch:
            import urllib.request
            req = urllib.request.Request(
                f"https://api.supermemory.ai/v3/documents/{doc['id']}",
                headers={"Authorization": f"Bearer {key}"}, method="DELETE")
            urllib.request.urlopen(req, timeout=30).read()
            deleted += 1
            time.sleep(0.05)
    print(f"cleanup: neo4j wiped; {deleted} supermemory docs deleted")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wipe-neo4j", action="store_true")
    parser.add_argument("--wipe-markov", action="store_true",
                        help="reset State/Scope only (keeps content, anchors, steps); "
                             "required before a re-replay so prequentially learned "
                             "test transitions from a prior round don't leak in")
    parser.add_argument("--ingest", choices=DATASETS)
    parser.add_argument("--wire", choices=DATASETS, help="backfill v5 state anchors")
    parser.add_argument("--wire-steps", choices=DATASETS, help="backfill v7 step nodes")
    parser.add_argument("--build", choices=DATASETS)
    parser.add_argument("--latency", choices=DATASETS)
    parser.add_argument("--quality", choices=DATASETS)
    parser.add_argument("--judge", choices=DATASETS)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--cleanup", action="store_true")
    parser.add_argument("--max-queries", type=int, default=150)
    parser.add_argument("--samples", type=int, default=40)
    args = parser.parse_args()
    if args.wipe_neo4j:
        wipe_neo4j()
    elif args.wipe_markov:
        g = open_graph()
        g.wipe_markov_layer()
        g.close()
        print("markov layer wiped (content, anchors, steps intact)")
    elif args.ingest:
        ingest(args.ingest)
    elif args.wire:
        wire(args.wire)
    elif args.wire_steps:
        wire_steps(args.wire_steps)
    elif args.build:
        build(args.build)
    elif args.latency:
        latency(args.latency, args.max_queries)
    elif args.quality:
        quality(args.quality, args.samples)
    elif args.judge:
        judge(args.judge)
    elif args.report:
        report()
    elif args.cleanup:
        cleanup()
    else:
        sys.exit("pick a phase (see module docstring)")


if __name__ == "__main__":
    main()
