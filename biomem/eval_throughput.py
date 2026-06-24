"""Measured end-to-end throughput — the moat's money shot.

Track 2's latency/throughput numbers were DERIVED (hit_rate x backend_cost). This
MEASURES them: replay real ToolBench tool-call chains through a pipeline where each
step needs a memory fetch (real `time.sleep` = backend latency) plus agent think-time
(real sleep). The anticipatory arm prefetches the predicted-next content in a
background thread that genuinely overlaps the agent's compute (`time.sleep` releases
the GIL), so a correct prediction = a cache hit = no blocking. Wall-clock via
`perf_counter`.

  reactive     : fetch blocks on the critical path, then compute  → step = backend+agent
  anticipatory : serve current from cache (0 on hit, else blocking fetch); then compute
                 the step WHILE prefetching predicted-next off-path → step = (1-hit)*backend
                 + max(agent, backend)   [a fetch slower than think-time can't be fully hidden]

Usage: python -m biomem.eval_throughput [--n 15 --backend-ms 140,500,800 --agent-ms 500 --scale 0.25]
"""

import argparse
import sys
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biomem.toolbench import load_chains


def _train(chains):
    trans = defaultdict(lambda: defaultdict(int))
    for seq in chains:
        for a, b in zip(seq, seq[1:]):
            trans[a][b] += 1
    return trans


def _predict(trans, s, k=3):
    return [x for x, _ in sorted(trans.get(s, {}).items(), key=lambda kv: -kv[1])[:k]]


def reactive_wall(seq, backend_s, agent_s):
    t0 = perf_counter()
    for _ in seq:
        time.sleep(backend_s)   # fetch BLOCKS on the critical path
        time.sleep(agent_s)     # agent compute
    return perf_counter() - t0


def anticipatory_wall(seq, trans, backend_s, agent_s, cache_size=5):
    cache: OrderedDict = OrderedDict()

    def warm(s):
        cache[s] = None
        cache.move_to_end(s)
        while len(cache) > cache_size:
            cache.popitem(last=False)

    hits = handoffs = 0
    t0 = perf_counter()
    with ThreadPoolExecutor(max_workers=2) as ex:
        for i, state in enumerate(seq):
            if i > 0:                       # serve content for the arriving step
                handoffs += 1
                if state in cache:
                    hits += 1               # prefetched/retained → no wait
                else:
                    time.sleep(backend_s)   # miss → blocking fetch
            warm(state)                     # retention
            preds = _predict(trans, state)
            # agent compute for this step, WHILE prefetching predicted-next (real overlap)
            fut = ex.submit(time.sleep, backend_s) if preds else None
            time.sleep(agent_s)
            if fut:
                fut.result()                # ensure prefetch done before next step
            for p in preds:
                warm(p)
    return perf_counter() - t0, (hits / handoffs if handoffs else 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=15, help="test chains")
    p.add_argument("--backend-ms", default="140,500,800")
    p.add_argument("--agent-ms", type=float, default=500)
    p.add_argument("--scale", type=float, default=0.25,
                   help="shrink real sleeps (ratios preserved) so the demo runs fast")
    p.add_argument("--granularity", default="api")
    a = p.parse_args()

    chains = load_chains(10 ** 9, a.granularity)
    split = int(len(chains) * 0.7)
    train, test = chains[:split], chains[split:split + a.n]
    trans = _train(train)
    agent_s = a.agent_ms / 1000 * a.scale

    print(f"measured throughput | {len(test)} real ToolBench chains | "
          f"agent think-time={a.agent_ms:.0f}ms | sleeps scaled x{a.scale}")
    print(f"{'backend':>9}{'reactive':>12}{'anticipatory':>14}{'speedup':>9}{'hit':>7}")
    for bms in [float(x) for x in a.backend_ms.split(",")]:
        backend_s = bms / 1000 * a.scale
        react = sum(reactive_wall(s, backend_s, agent_s) for s in test)
        antic = hh = 0.0
        for s in test:
            w, h = anticipatory_wall(s, trans, backend_s, agent_s)
            antic += w
            hh += h
        print(f"{bms:>7.0f}ms{react:>10.2f}s{antic:>12.2f}s{react / antic:>8.2f}x{hh / len(test):>7.0%}")
    print("\nMeasured wall-clock (real sleeps + real thread overlap). The win peaks when the "
          "backend fetch ~= agent think-time (a fetch slower than think-time can't be fully hidden).")


if __name__ == "__main__":
    main()
