"""v2: Graphiti-backed content layer under the kgmm transition layer.

Division of labor (what the v1 quality eval showed is needed):
- kgmm transition layer  -> WHEN to fetch and FOR WHAT (93% hit rate, unchanged)
- Graphiti + Neo4j       -> WHAT the bundle contains: real episode content,
  LLM-extracted entities and relationship facts, semantically searched

Ingestion: one episode per train trajectory (issue + resolution steps),
group_id = repo. Prefetch: when the transition layer predicts a state, the
bundle is filled by a Graphiti hybrid search scoped to the repo, querying
"<predicted state> in the context of <issue>".

Requires: kgmm-neo4j container (bolt://localhost:7688) and OPENAI_API_KEY
(Graphiti's default extraction LLM gpt-4.1-mini + text-embedding-3-small).

Usage (.venv/bin/python, where graphiti-core is installed):
  .venv/bin/python eval/graphiti_v2.py --ingest 60
  .venv/bin/python eval/graphiti_v2.py --collect 40
  python3 eval/quality_eval.py --judge && python3 eval/quality_eval.py --report
"""

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kgmm.prefetch import PrefetchCoordinator
from kgmm.simulation import ForwardSimulator
from kgmm.graph import GLOBAL
from kgmm.transitions import dedup_consecutive
from eval.v1.supermemory_compare import api_key, sm_request, response_text
from eval.v1.swe_eval import load_trajectories, warm_up
from eval.v1.quality_eval import SAMPLES_FILE

if not os.environ.get("OPENAI_API_KEY"):
    _key_file = Path.home() / ".openai_key"
    if _key_file.exists():
        os.environ["OPENAI_API_KEY"] = _key_file.read_text().strip()

NEO4J_URI = "bolt://localhost:7688"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "kgmm-v2-password"

EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)


def group_id(repo: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "-", repo)[:80]


def make_graphiti():
    from graphiti_core import Graphiti
    from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig

    # v4: full-width text-embedding-3-small (Graphiti defaults to a 1024
    # truncation; we standardize on the native 1536 so every component —
    # linker, extractor resolver, Graphiti search — shares one width)
    embedder = OpenAIEmbedder(config=OpenAIEmbedderConfig(
        embedding_model="text-embedding-3-small", embedding_dim=1536))
    return Graphiti(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, embedder=embedder)


# --- ingest -----------------------------------------------------------------

def episode_body(t: dict) -> str:
    steps = [s for s in t["texts"] if s][:6]
    workflow = "\n".join(f"- {s[:200]}" for s in steps)
    return f"Issue in {t['repo']}:\n{t['issue'][:800]}\n\nHow the agent resolved it:\n{workflow}"


async def ingest(max_episodes: int) -> None:
    from graphiti_core.nodes import EpisodeType

    train, test = load_trajectories()
    # only ingest repos that the quality eval will actually query
    test_repos = {t["repo"] for t in test[:12]}
    chosen = [t for t in train if t["repo"] in test_repos][:max_episodes]
    print(f"ingesting {len(chosen)} train trajectories across {len(test_repos)} repos")

    g = make_graphiti()
    await g.build_indices_and_constraints()
    for i, t in enumerate(chosen):
        await g.add_episode(
            name=f"{t['repo']}-{i}",
            episode_body=episode_body(t),
            source=EpisodeType.text,
            source_description="resolved SWE-agent trajectory",
            reference_time=EPOCH,
            group_id=group_id(t["repo"]),
        )
        print(f"  [{i + 1}/{len(chosen)}] {t['repo']}")
    await g.close()
    print("ingest done")


# --- collect (same sample format as quality_eval; judge/report reused) -------

class GraphitiFacts:
    """fact_source for PrefetchCoordinator: semantic facts from Graphiti."""

    def __init__(self, graphiti):
        self.g = graphiti
        self.repo = ""
        self.issue = ""
        self.build_ms: list[float] = []

    def set_context(self, repo: str, issue: str) -> None:
        self.repo, self.issue = repo, issue

    def __call__(self, node: str) -> list[str]:
        query = f"{node.replace('_', ' ')} — {self.issue[:250]}"
        t0 = perf_counter()
        results = asyncio.get_event_loop().run_until_complete(
            self.g.search(query, group_ids=[group_id(self.repo)], num_results=8)
        )
        self.build_ms.append((perf_counter() - t0) * 1000)
        return [edge.fact for edge in results if getattr(edge, "fact", None)]


def collect(n_samples: int) -> None:
    key = api_key()
    train, test = load_trajectories()
    store, model, clock = warm_up(train)
    simulator = ForwardSimulator(model)
    facts = GraphitiFacts(make_graphiti())
    prefetcher = PrefetchCoordinator(store, min_probability=0.05, fact_source=facts)

    samples, hits, consumed = [], 0, 0
    for t in test:
        seq = dedup_consecutive(t["states"])
        texts = t["texts"]
        facts.set_context(t["repo"], t["issue"])
        prefetcher.prefetch([])
        for i, state in enumerate(seq):
            step_text = texts[i - 1] if 0 < i <= len(texts) else t["issue"][:300]
            if len(samples) < n_samples and i + 1 < len(seq):
                data, _ = sm_request("/v4/search", {
                    "q": step_text[:500], "containerTag": t["repo"], "limit": 5,
                }, key)
                bundle, was_prefetched = prefetcher.consume(state)
                consumed += 1
                hits += was_prefetched
                next_steps = [s for s in texts[i:i + 2] if s]
                samples.append({
                    "repo": t["repo"],
                    "issue": t["issue"][:600],
                    "current_state": state,
                    "current_step": step_text[:400],
                    "actual_next": " | ".join(next_steps)[:600] or seq[i + 1],
                    "sm_context": response_text(data)[:2000],
                    "kg_context": bundle.render()[:2000],
                })
                time.sleep(0.05)
            predictions = simulator.predict(t["repo"], state, k=3,
                                            min_probability=0.05, now=clock)
            prefetcher.prefetch(predictions)
            if i + 1 < len(seq):
                store.record_transition(t["repo"], state, seq[i + 1], now=clock)
                store.record_transition(GLOBAL, state, seq[i + 1], now=clock)
        store.increment_session_count(t["repo"])
        clock += 600
        if len(samples) >= n_samples:
            break

    # don't clobber the v1 results: archive them once
    v1 = SAMPLES_FILE.with_name("quality_samples_v1.jsonl")
    if SAMPLES_FILE.exists() and not v1.exists():
        SAMPLES_FILE.rename(v1)
    with open(SAMPLES_FILE, "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    print(f"collected {len(samples)} samples -> {SAMPLES_FILE} (v1 archived)")
    print(f"prefetch hit rate during collection: {hits}/{consumed} ({hits / consumed:.1%})")
    if facts.build_ms:
        print(f"graphiti bundle build: avg {statistics.mean(facts.build_ms):.0f}ms, "
              f"p95 {sorted(facts.build_ms)[int(0.95 * len(facts.build_ms))]:.0f}ms "
              f"(off critical path on hits, on it for misses)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ingest", type=int, metavar="N")
    parser.add_argument("--collect", type=int, metavar="N")
    args = parser.parse_args()
    if args.ingest:
        asyncio.get_event_loop().run_until_complete(ingest(args.ingest))
    elif args.collect:
        collect(args.collect)
    else:
        sys.exit("pass --ingest N or --collect N")


if __name__ == "__main__":
    main()
