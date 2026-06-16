"""v8 offline sweep: prefetch breadth policies, evaluated without API calls.

v7 showed 53% (SWE) / 62% (OH) of prefetched bundles are built but never
consumed under the cumulative-coverage rule (coverage=0.8, max_k=3). Breadth
policy only changes WHICH predicted states get bundles — bundle content and the
reactive fallback are untouched — so it can be swept offline: replay the exact
prequential loop from eval.replay() against Neo4j transitions alone (no
Supermemory, no embeddings) and score every candidate policy on the same
prediction stream.

The baseline must reproduce v7's published built/wasted/hit numbers, which
validates the simulator. Accounting mirrors PrefetchCoordinator: the cache is
replaced every round, a hit pops one bundle, waste = built - hits.

What this experiment concluded (and why v8 ships `entropy .45/.80`):
  - entropy gating does NOT cut waste (diffuse distributions get k=3 more often
    -> more waste) but is the only policy that RAISES hit rate (going wider when
    uncertain) — chosen because hit rate is the priority;
  - a per-bundle probability floor is the only waste-cutting lever, monotone:
    floor=.25 cuts waste 53->44% / 62->55% for -1.3 / -4.7pt hit rate.

Usage:  .venv/bin/python v8/breadth_sweep.py [swe oh]
NOTE: wipes + rebuilds the Markov layer (State/Scope) from train — the same
reset any real re-run requires. Content/anchors/steps untouched.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from v8.eval import EPOCH_TS, open_graph, scope
from v8.datasets import load_dataset
from v8.simulation import ForwardSimulator
from v8.transitions import TransitionModel, dedup_consecutive


def cov(threshold):
    def fn(ranked):
        kept, mass = [], 0.0
        for p in ranked:
            kept.append(p)
            mass += p.probability
            if mass >= threshold:
                break
        return kept
    return fn


def floor(tau):
    return lambda ranked: [p for p in ranked if p.probability >= tau]


def entropy(t1, t2):
    """k from normalized Shannon entropy of the (renormalized) candidate
    distribution: peaked -> 1 bundle, mid -> 2, diffuse -> 3. This is the v8
    policy (ForwardSimulator.predict_entropy_adaptive)."""
    def fn(ranked):
        if not ranked:
            return []
        total = sum(p.probability for p in ranked)
        ps = [p.probability / total for p in ranked]
        if len(ps) == 1:
            return ranked[:1]
        h = -sum(x * math.log(x) for x in ps if x > 0) / math.log(len(ps))
        k = 1 if h < t1 else 2 if h < t2 else 3
        return ranked[:k]
    return fn


def top1_floor(tau):
    """Hybrid: always keep the top prediction (pure floors serve nothing when
    p1 < tau, guaranteeing a miss), floor only ranks 2-3."""
    return lambda ranked: ranked[:1] + [p for p in ranked[1:] if p.probability >= tau]


POLICIES = {
    "baseline cov=.80": cov(0.80),          # what v4-v7 shipped
    "floor=.25": floor(0.25),
    "floor=.30": floor(0.30),
    "top1+fl=.30": top1_floor(0.30),
    "entropy .45/.80 (v8)": entropy(0.45, 0.80),
    "entropy .60/.90": entropy(0.60, 0.90),
    "top1": lambda ranked: ranked[:1],
}


def sweep(ds: str, max_handoffs: int = 150) -> None:
    train, test = load_dataset(ds)
    graph = open_graph()
    graph.wipe_markov_layer()
    model = TransitionModel(graph, global_scope=f"{ds}:__global__")
    for i, t in enumerate(train):
        model.process_session(scope(ds, t["repo"]), t["states"], now=EPOCH_TS + i * 600)
    simulator = ForwardSimulator(model)

    stats = {name: {"built": 0, "hits": 0, "cache": set()} for name in POLICIES}
    clock = EPOCH_TS + len(train) * 600
    handoffs = 0
    for t in test:
        seq = dedup_consecutive(t["states"])
        sc = scope(ds, t["repo"])
        for st in stats.values():  # replay's prefetch([]) at session start
            st["cache"] = set()
        for i, state in enumerate(seq):
            if handoffs < max_handoffs and i + 1 < len(seq):
                handoffs += 1
                for st in stats.values():
                    if state in st["cache"]:
                        st["hits"] += 1
                        st["cache"].discard(state)
            ranked = simulator.predict(sc, state, k=3, min_probability=0.05, now=clock)
            for name, policy in POLICIES.items():
                kept = policy(ranked)
                stats[name]["cache"] = {p.node for p in kept}
                stats[name]["built"] += len(kept)
            if i + 1 < len(seq):
                graph.record_transition(sc, state, seq[i + 1], now=clock)
                graph.record_transition(f"{ds}:__global__", state, seq[i + 1], now=clock)
        graph.increment_session_count(sc)
        clock += 600
        if handoffs >= max_handoffs:
            break
    graph.close()

    print(f"\n========== {ds} ({handoffs} measured handoffs) ==========")
    print(f"{'policy':<22}{'built':>7}{'hits':>6}{'hit%':>7}{'waste':>7}{'waste%':>8}")
    for name, st in stats.items():
        waste = st["built"] - st["hits"]
        print(f"{name:<22}{st['built']:>7}{st['hits']:>6}"
              f"{st['hits'] / handoffs:>7.1%}{waste:>7}"
              f"{waste / max(st['built'], 1):>8.1%}")


if __name__ == "__main__":
    for ds in (sys.argv[1:] or ("swe", "oh")):
        sweep(ds)
