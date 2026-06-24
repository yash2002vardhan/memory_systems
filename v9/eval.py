"""The system: anticipatory prefetch + BM25 repo-code content.

At each step the agent's state is classified, a Markov model predicts the next
state(s), and BM25 content for them is prefetched during the agent's think-time —
so the next retrieval is a cache hit instead of a blocking call. The content
backend is BM25 over the repo's own source; the timing layer is the contribution.

Everything is local: in-memory transitions (mem_store), repo cloned + chunked on
demand (repo_store). No Neo4j, no Graphiti, no Supermemory, no embeddings. The only
external call is the GPT judge in the optional --quality/--judge phases.

Phases:
  --latency {swe,oh} [--max-queries 150] [--max-chunks 1200]
  --quality {swe,oh} [--samples 40]      collect served content for judging
  --judge   {swe,oh}                      GPT scores the served content (0-10)
  --report
"""

import argparse
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from v9.datasets import load_dataset
from v9.transitions import TransitionModel, dedup_consecutive
from v9.simulation import ForwardSimulator
from v9.prefetch import PrefetchCoordinator, estimate_tokens
from v9.mem_store import MemStore
from v9.repo_store import RepoIndexStore
from v9.repo_facts import BM25RepoFacts

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
REPOS = HERE / "repos"
CACHE = HERE / "cache"
DATASETS = ("swe", "oh")
EPOCH_TS = 1_780_000_000.0

JUDGE_PROMPT = """\
A coding agent working on a GitHub issue is at a specific step; the memory system
retrieved context to help it with what comes next. You know what the agent actually
did next — judge how useful each context would have been for that.

Issue (abridged): {issue}

Agent's current step: {current_step}

What the agent ACTUALLY did next: {actual_next}

--- Context A ---
{context_a}
--- Context B ---
{context_b}

Score each context 0-10 for usefulness toward the actual next step:
0 = empty/irrelevant/misleading, 5 = somewhat relevant background,
10 = directly anticipates the next step's needs.
Judge usefulness of the CONTENT, not verbosity. An empty context is 0.

Reply with ONLY this JSON, no other text:
{{"score_a": <0-10>, "score_b": <0-10>, "reason": "<one sentence>"}}
"""


def scope(ds: str, repo: str) -> str:
    return f"{ds}:{repo}"


def parse_sha(ds: str, instance_id: str) -> str:
    """SWE: owner__name.SHA8.func_...  | OH: owner__name-SHA40."""
    return instance_id.split(".")[1] if ds == "swe" else instance_id.rsplit("-", 1)[1]


def percentile(values, p):
    if not values:
        return 0.0
    return statistics.quantiles(values, n=100)[p - 1] if len(values) >= 2 else values[0]


def judge_openai(prompt: str) -> dict:
    from openai import OpenAI
    response = OpenAI().chat.completions.create(
        model="gpt-4.1-mini", response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt + "\nReply with JSON only."}],
        timeout=60)
    return json.loads(response.choices[0].message.content)


def replay(ds: str, max_handoffs: int, max_chunks: int, collect: int = 0):
    train, test = load_dataset(ds)
    store = RepoIndexStore(REPOS, CACHE, max_chunks=max_chunks)
    tstore = MemStore()
    model = TransitionModel(tstore, global_scope=f"{ds}:__global__")
    for i, t in enumerate(train):
        model.process_session(scope(ds, t["repo"]), t["states"], now=EPOCH_TS + i * 600)
    sim = ForwardSimulator(model)
    facts = BM25RepoFacts(store)
    pf = PrefetchCoordinator(min_probability=0.05, fact_source=facts)

    rx_lat, rx_tok, kg_lat, kg_tok = [], [], [], []
    kg_hits = handoffs = 0
    samples = []
    clock = EPOCH_TS + len(train) * 600
    for t in test:
        seq = dedup_consecutive(t["states"])
        if len(seq) < 2:
            continue
        sha = parse_sha(ds, t["instance_id"])
        facts.set_context(t["repo"], sha, t["issue"])
        if not facts.ready:   # clone/checkout/chunk failed -> skip cleanly
            continue
        sc = scope(ds, t["repo"])
        texts = t["texts"]
        pf.prefetch([])
        for i, state in enumerate(seq):
            step_text = (texts[i - 1] if 0 < i <= len(texts) else "") or t["issue"][:300]
            if handoffs < max_handoffs and i + 1 < len(seq):
                # reactive BM25 (blocking) — the baseline a non-anticipatory agent pays
                t0 = perf_counter()
                rx = store.retrieve_bm25(t["repo"], sha, step_text, k=5)
                rx_lat.append((perf_counter() - t0) * 1000)
                rx_tok.append(estimate_tokens("\n\n".join(rx)))
                handoffs += 1
                # ours: serve prefetched content from cache (hit ~0) or build on miss
                t0 = perf_counter()
                bundle, hit = pf.consume(state)
                kg_lat.append((perf_counter() - t0) * 1000)
                kg_tok.append(bundle.token_estimate)
                kg_hits += hit
                if len(samples) < collect:
                    nxt = [s for s in texts[i:i + 2] if s]
                    samples.append({
                        "repo": t["repo"], "issue": t["issue"][:600],
                        "current_state": state, "current_step": step_text[:400],
                        "actual_next": " | ".join(nxt)[:600] or seq[i + 1],
                        "bm25_context": bundle.render()[:2000],
                    })
            preds = sim.predict_entropy_adaptive(sc, state, max_k=3, now=clock)
            pf.prefetch(preds)
            if i + 1 < len(seq):
                tstore.record_transition(sc, state, seq[i + 1], now=clock)
                tstore.record_transition(f"{ds}:__global__", state, seq[i + 1], now=clock)
        tstore.increment_session_count(sc)
        clock += 600
        if handoffs >= max_handoffs:
            break

    r = {
        "dataset": ds, "handoffs": handoffs,
        "rx_avg_ms": statistics.mean(rx_lat), "rx_p95_ms": percentile(rx_lat, 95),
        "rx_total_s": sum(rx_lat) / 1000, "rx_tokens": statistics.mean(rx_tok),
        "kg_avg_ms": statistics.mean(kg_lat), "kg_p95_ms": percentile(kg_lat, 95),
        "kg_total_s": sum(kg_lat) / 1000, "kg_tokens": statistics.mean(kg_tok),
        "hit_rate": kg_hits / handoffs if handoffs else 0,
        "bundles_built": pf.stats.prefetched_bundles, "bundles_wasted": pf.stats.wasted_bundles,
        "prefetch_build_ms": statistics.mean(facts.build_ms) if facts.build_ms else 0,
    }
    return r, samples


def latency(ds, n, max_chunks):
    DATA.mkdir(exist_ok=True)
    r, _ = replay(ds, n, max_chunks)
    (DATA / f"pref_latency_{ds}.json").write_text(json.dumps(r, indent=2))
    print(json.dumps(r, indent=2))


def quality(ds, n, max_chunks):
    DATA.mkdir(exist_ok=True)
    _, s = replay(ds, n, max_chunks, collect=n)
    with open(DATA / f"pref_quality_{ds}.jsonl", "w") as f:
        for x in s:
            f.write(json.dumps(x) + "\n")
    print(f"[{ds}] {len(s)} quality samples -> pref_quality_{ds}.jsonl")


def judge(ds):
    """Absolute usefulness of the served content: GPT scores it (vs an empty foil)."""
    import random
    samples = [json.loads(l) for l in open(DATA / f"pref_quality_{ds}.jsonl")]
    rng = random.Random(42)
    out = []
    for i, s in enumerate(samples):
        bm_first = rng.random() < 0.5
        prompt = JUDGE_PROMPT.format(
            issue=s["issue"], current_step=s["current_step"], actual_next=s["actual_next"],
            context_a=(s["bm25_context"] if bm_first else "(empty)") or "(empty)",
            context_b=("(empty)" if bm_first else s["bm25_context"]) or "(empty)")
        v = {}
        try:
            p = judge_openai(prompt)
            v["bm25"] = p["score_a"] if bm_first else p["score_b"]
        except Exception as e:
            print(f"  {i} judge failed: {e}")
        out.append(v)
        print(f"  {i}: bm25={v.get('bm25')}")
    with open(DATA / f"pref_verdicts_{ds}.jsonl", "w") as f:
        for v in out:
            f.write(json.dumps(v) + "\n")


def report():
    for ds in DATASETS:
        lf = DATA / f"pref_latency_{ds}.json"
        if not lf.exists():
            continue
        r = json.loads(lf.read_text())
        name = "SWE-smith" if ds == "swe" else "OpenHands"
        print(f"\n===== {name}: prefetch + BM25 =====")
        print(f"hit rate {r['hit_rate']:.1%} | waste {r['bundles_wasted']}/{r['bundles_built']} "
              f"| prefetch build {r['prefetch_build_ms']:.2f}ms off-path")
        print(f"{'':<22}{'reactive':>12}{'ours/cache':>13}{'tokens':>9}")
        print(f"{'avg latency/handoff':<22}{r['rx_avg_ms']:>10.2f}ms{r['kg_avg_ms']:>11.3f}ms{r['kg_tokens']:>9.0f}")
        print(f"{'total blocking':<22}{r['rx_total_s']:>11.3f}s{r['kg_total_s']:>12.4f}s")
        vf = DATA / f"pref_verdicts_{ds}.jsonl"
        if vf.exists():
            bm = [json.loads(l)["bm25"] for l in open(vf) if l.strip() and "bm25" in l]
            if bm:
                print(f"served content usefulness: {statistics.mean(bm):.2f}/10 over {len(bm)} handoffs")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--latency", choices=DATASETS)
    p.add_argument("--quality", choices=DATASETS)
    p.add_argument("--judge", choices=DATASETS)
    p.add_argument("--report", action="store_true")
    p.add_argument("--max-queries", type=int, default=150)
    p.add_argument("--samples", type=int, default=40)
    p.add_argument("--max-chunks", type=int, default=1200)
    a = p.parse_args()
    if a.latency:
        latency(a.latency, a.max_queries, a.max_chunks)
    elif a.quality:
        quality(a.quality, a.samples, a.max_chunks)
    elif a.judge:
        judge(a.judge)
    elif a.report:
        report()
    else:
        sys.exit("pick a phase")


if __name__ == "__main__":
    main()
