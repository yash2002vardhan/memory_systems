"""v8 offline sweep: prefetch breadth policies, evaluated without API calls.

The v7 runs showed 53% (SWE) / 62% (OH) of prefetched bundles are built but
never consumed, under the existing cumulative-coverage rule (predict_adaptive,
coverage=0.8, max_k=3). Breadth policy only changes WHICH predicted states get
bundles — bundle content and the reactive fallback are untouched — so the
policy can be swept offline: replay the exact prequential loop from
holistic_eval.replay() against Neo4j transitions alone (no Supermemory, no
embeddings) and score every candidate policy on the same prediction stream.

For each round, the full ranked distribution is computed once and each policy
picks its keep-set, so all policies see identical conditions; the baseline
must reproduce v7's published built/wasted/hit numbers, which validates the
simulator.

Accounting mirrors PrefetchCoordinator: cache is replaced every round, a hit
pops one bundle, waste = built - hits (the real counter ignores the final
round's leftovers, so totals can differ by ~1).

Usage:  .venv/bin/python eval/v4/breadth_sweep.py [swe oh]
NOTE: wipes the Markov layer (State/Scope) and rebuilds it from train —
the same reset any real re-run requires. Content/anchors/steps untouched.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval.v4.holistic_eval import (EPOCH_TS, ScopedTransitionModel,
                                   load_dataset, open_graph, scope)
from kgmm.simulation import ForwardSimulator
from kgmm.transitions import dedup_consecutive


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
    distribution: peaked -> 1 bundle, mid -> 2, diffuse -> 3."""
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


def combo(threshold, tau):
    base = cov(threshold)
    return lambda ranked: [p for p in base(ranked) if p.probability >= tau]


def top1_floor(tau):
    """Round 2 hybrid: always keep the top prediction (pure floors serve
    nothing when p1 < tau, guaranteeing a miss), floor only ranks 2-3."""
    return lambda ranked: ranked[:1] + [p for p in ranked[1:] if p.probability >= tau]


# round 1 findings (150 handoffs each): entropy gating REFUTED (diffuse
# distributions get k=3 more often -> waste up); per-bundle floor is the only
# lever that cuts waste (SWE fl=.30: 53->34% for -2.7pt hit; OH trades badly,
# rank-2/3 bundles carry ~1/3 of hits). Round 2 sweeps the top1+floor hybrids.
POLICIES = {
    "baseline cov=.80": cov(0.80),  # what v4-v7 shipped
    "floor=.25": floor(0.25),
    "floor=.30": floor(0.30),
    "top1+fl=.25": top1_floor(0.25),
    "top1+fl=.30": top1_floor(0.30),
    "top1+fl=.35": top1_floor(0.35),
    "top1+fl=.40": top1_floor(0.40),
}


def sweep(ds: str, max_handoffs: int = 150) -> None:
    train, test = load_dataset(ds)
    graph = open_graph()
    graph.wipe_markov_layer()
    model = ScopedTransitionModel(graph, global_scope=f"{ds}:__global__")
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
    print(f"{'policy':<18}{'built':>7}{'hits':>6}{'hit%':>7}{'waste':>7}{'waste%':>8}")
    for name, st in stats.items():
        waste = st["built"] - st["hits"]
        print(f"{name:<18}{st['built']:>7}{st['hits']:>6}"
              f"{st['hits'] / handoffs:>7.1%}{waste:>7}"
              f"{waste / max(st['built'], 1):>8.1%}")


if __name__ == "__main__":
    for ds in (sys.argv[1:] or ("swe", "oh")):
        sweep(ds)
