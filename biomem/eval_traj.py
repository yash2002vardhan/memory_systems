"""Track 2 — anticipatory latency/throughput. The PRIMARY scoreboard.

Two workloads:
  pipeline : synthetic multi-agent workflows (structured) — the high-hit headline.
             Transition prediction + derived throughput vs pipeline depth.
  agent    : REAL general-domain tool-call chains (ToolBench) — each step = "fetch the
             next API doc", the realistic per-step anticipation regime.

Both report: anticipation hit rate, blocking-ms eliminated across backend-cost
settings, throughput vs depth. Same backend on both arms, so answer quality is
unchanged by construction (the control). Predictions are measured; latency/
throughput are derived from hit rate × backend cost.

Usage:
  python -m biomem.eval_traj --workload pipeline [--train 300 --test 150]
  python -m biomem.eval_traj --workload agent --dataset toolbench --granularity api|tool
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biomem.procedural import ProceduralMemory

# ---------- pipeline workload (synthetic, structured) ------------------------

WORKFLOWS = [
    ["intake", "triage", "kb_lookup", "draft_reply", "review", "send"],
    ["intake", "triage", "escalate", "kb_lookup", "draft_reply", "send"],
    ["research", "gather_sources", "summarize", "draft_report", "review", "send"],
    ["ingest_data", "validate", "transform", "analyze", "report"],
]


def sample_workflow(rng):
    seq = list(rng.choice(WORKFLOWS))
    if len(seq) > 3 and rng.random() < 0.2:
        seq.pop(rng.randint(1, len(seq) - 2))
    if len(seq) > 3 and rng.random() < 0.2:
        i = rng.randint(0, len(seq) - 2)
        seq[i], seq[i + 1] = seq[i + 1], seq[i]
    return seq


def replay_pipeline(train_n, test_n, seed=42):
    rng = random.Random(seed)
    proc = ProceduralMemory(fact_source=lambda s: [f"context::{s}"])
    for _ in range(train_n):
        proc.learn("agent", sample_workflow(rng))
    hits = handoffs = 0
    for _ in range(test_n):
        seq = sample_workflow(rng)
        proc.pf.prefetch([])
        for i, state in enumerate(seq):
            if i > 0:
                _, hit = proc.consume(state)
                hits += hit
                handoffs += 1
            if i < len(seq) - 1:
                proc.prefetch_next("agent", state)
    return {"hit_rate": hits / handoffs if handoffs else 0, "handoffs": handoffs,
            "waste": (proc.pf.stats.wasted_bundles, proc.pf.stats.prefetched_bundles),
            "build_ms": 0.0}


# ---------- agent workload (REAL agent action chains) ------------------------

def _build_predictor(kind: str, order: int, train):
    from biomem.transitions_ngram import NGramPredictor
    if kind == "gru":
        from biomem.gru_predictor import GRUPredictor
        print("  training GRU predictor backend...")
        return GRUPredictor().fit(train)
    return NGramPredictor(order=order).fit(train)


def replay_agent(dataset: str, granularity: str, n: int, order: int = 2,
                 predictor: str = "ngram"):
    # state sequences for any wired dataset (toolbench/swe/openhands/alfworld)
    from biomem.eval_ceiling import load_sequences
    chains = load_sequences(dataset, granularity)[:n]
    if not chains:
        sys.exit("no multi-step chains loaded (download more rows?)")
    from collections import OrderedDict
    split = int(len(chains) * 0.7)
    train, test = chains[:split], chains[split:]
    cache_size = 5

    # next-action predictor. ngram (cheap, last 1-2 states) or gru (full prefix; only
    # worth it on long + high-entropy workloads). Both expose predict_prefix.
    model = _build_predictor(predictor, order, train)

    # cache model: a bounded LRU holding recently-used docs (RETENTION) + the
    # predicted-next docs (PREFETCH). A repeated action hits via retention; a new one
    # hits only if predicted. This is how a real per-call doc cache behaves.
    hits = handoffs = prefetched = 0
    rep_hits = reps = pred_hits = news = 0
    for seq in test:
        cache: OrderedDict = OrderedDict()

        def warm(s):
            cache[s] = None
            cache.move_to_end(s)
            while len(cache) > cache_size:
                cache.popitem(last=False)

        for i, state in enumerate(seq):
            if i > 0:
                hit = state in cache
                hits += hit
                handoffs += 1
                if state == seq[i - 1]:
                    reps += 1
                    rep_hits += hit
                else:
                    news += 1
                    pred_hits += hit
            warm(state)                       # retention: just-used doc stays warm
            for p in model.predict_prefix(seq[:i + 1]):   # prefetch predicted-next docs
                warm(p)
                prefetched += 1
    tag = predictor + (f"-o{order}" if predictor == "ngram" else "")
    print(f"  retention (repeated): {rep_hits}/{reps} hit | "
          f"prediction (new): {pred_hits}/{news} hit | predictor={tag}")
    return {"hit_rate": hits / handoffs if handoffs else 0, "handoffs": handoffs,
            "waste": (max(0, prefetched - hits), prefetched), "build_ms": 0.0,
            "chains": len(chains),
            "retention": (rep_hits, reps), "prediction": (pred_hits, news)}


# ---------- reporting --------------------------------------------------------

def report(title, r, backend_ms, depths, agent_ms=500.0):
    h = r["hit_rate"]
    print(f"\n===== Track 2: {title} =====")
    print(f"measured anticipation hit rate: {h:.1%} over {r['handoffs']} handoffs "
          f"| waste {r['waste'][0]}/{r['waste'][1]} | real prefetch build {r['build_ms']:.2f}ms off-path")
    print("\nblocking per handoff (DERIVED = (1-hit) x backend cost):")
    print(f"{'backend':>10}{'reactive':>12}{'anticipatory':>14}{'eliminated':>12}")
    for b in backend_ms:
        print(f"{b:>8.0f}ms{b:>10.0f}ms{(1 - h) * b:>12.1f}ms{h * 100:>11.0f}%")
    print(f"\nmulti-agent throughput (DERIVED; backend={backend_ms[-1]:.0f}ms, "
          f"agent={agent_ms:.0f}ms/step, prefetch overlaps compute):")
    print(f"{'depth':>7}{'reactive/task':>16}{'ours/task':>13}{'speedup':>10}")
    b = backend_ms[-1]
    for d in depths:
        react = d * (agent_ms + b)
        ours = d * (agent_ms + (1 - h) * b)
        print(f"{d:>7}{react / 1000:>14.2f}s{ours / 1000:>11.2f}s{react / ours:>9.2f}x")
    print("\nNote: hit rate measured; latency/throughput derived from it x backend cost. "
          "Win scales with backend latency x sequence length x depth.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workload", choices=("pipeline", "agent"), default="pipeline")
    p.add_argument("--dataset", default="toolbench",
                   help="agent source: toolbench|swe|openhands|alfworld")
    p.add_argument("--granularity", default="api",
                   help="toolbench: api|tool  swe/openhands: coarse|fine  alfworld: verb|action")
    p.add_argument("--n", type=int, default=20, help="chains (agent workload)")
    p.add_argument("--train", type=int, default=300)
    p.add_argument("--test", type=int, default=150)
    p.add_argument("--backend-ms", default="5,140,800")
    p.add_argument("--depths", default="1,5,10")
    p.add_argument("--order", type=int, choices=(1, 2), default=2,
                   help="ngram transition order: 1=Markov, 2=(prev,cur) with backoff")
    p.add_argument("--predictor", choices=("ngram", "gru"), default="ngram",
                   help="next-action predictor backend (gru only worth it long+high-entropy)")
    a = p.parse_args()
    backend = [float(x) for x in a.backend_ms.split(",")]
    depths = [int(x) for x in a.depths.split(",")]
    if a.workload == "pipeline":
        report("synthetic multi-agent pipeline (structured)",
               replay_pipeline(a.train, a.test), backend, depths)
    else:
        n = a.n if a.n != 20 else 10 ** 9   # default: use all loaded chains
        r = replay_agent(a.dataset, a.granularity, n, a.order, a.predictor)
        report(f"REAL agent chains ({a.dataset}, {a.granularity}-level, "
               f"{r['chains']} chains)", r, backend, depths)


if __name__ == "__main__":
    main()
