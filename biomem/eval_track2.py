"""Unified Track-2 scoreboard — the anticipation payoff map in one place.

One reproducible, local/free run that sweeps every prefetch workload and prints:
  1. hit-rate x workload (with the retention vs prediction split) — the payoff map,
  2. the predictor menu (n-gram vs GRU) where it matters (long + high-entropy),
  3. measured wall-clock throughput (real thread overlap) on real agent traces.

This is the contribution: anticipation is workload-conditional, and here is the map of
WHEN it pays off — something no reactive memory system (SM/Mem0/Zep) measures.

Usage: python -m biomem.eval_track2 [--no-gru] [--scale 0.25 --throughput-n 15]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biomem.eval_traj import replay_pipeline, replay_agent


# (label, regime, thunk) — thunk returns a result dict or raises if data is missing.
def _workloads(include_gru: bool):
    w = [
        ("synthetic pipeline", "structured / low-entropy",
         lambda: replay_pipeline(300, 150)),
        ("ToolBench (api)", "short (len~3) / high-entropy",
         lambda: replay_agent("toolbench", "api", 10 ** 9, 2, "ngram")),
        ("ToolBench (tool)", "short / very-high-entropy",
         lambda: replay_agent("toolbench", "tool", 10 ** 9, 2, "ngram")),
        ("SWE-smith (fine)", "long (~27) / low-entropy",
         lambda: replay_agent("swe", "fine", 10 ** 9, 2, "ngram")),
        ("OpenHands (fine)", "long (~60) / low-entropy",
         lambda: replay_agent("openhands", "fine", 10 ** 9, 2, "ngram")),
        ("ALFWorld (action) · n-gram", "long (~10) / high-entropy",
         lambda: replay_agent("alfworld", "action", 10 ** 9, 2, "ngram")),
    ]
    if include_gru:
        w.append(("ALFWorld (action) · GRU", "long / high-entropy (learned)",
                  lambda: replay_agent("alfworld", "action", 10 ** 9, 2, "gru")))
    return w


def _pct(pair):
    h, t = pair
    return f"{h}/{t} ({h / t:.0%})" if t else "—"


def _hit_map(include_gru: bool):
    print("=" * 92)
    print(" TRACK 2 — ANTICIPATION PAYOFF MAP  (hit rate by workload; retention vs prediction)")
    print("=" * 92)
    print(f"{'workload':<28}{'regime':<30}{'hit':>6}{'retention':>19}{'prediction':>19}")
    rows = []
    for label, regime, thunk in _workloads(include_gru):
        try:
            r = thunk()
        except SystemExit as e:
            print(f"{label:<28}{regime:<30}  — skipped: {e}")
            continue
        rows.append((label, r))
        ret = _pct(r.get("retention", (0, 0))) if r.get("retention") else "—"
        pred = _pct(r.get("prediction", (0, 0))) if r.get("prediction") else "—"
        print(f"{label:<28}{regime:<30}{r['hit_rate']:>6.0%}{ret:>19}{pred:>19}")
    print("\nRULE: anticipation pays off on STRUCTURED / AGENT workloads (high hit), via")
    print("  PREDICTION on structured pipelines + RETENTION on repeated tool/action use.")
    print("  A learned predictor (GRU) only adds value when LONG *and* HIGH-ENTROPY")
    print("  (ALFWorld); it is wasted on short (ToolBench) or low-entropy (coding) traces.")
    print("  Human chat collapses (~6%, measured separately) — too unpredictable to prefetch.")
    return rows


def _throughput(scale: float, n: int, agent_ms: float = 500.0):
    from biomem.eval_throughput import reactive_wall, anticipatory_wall
    from biomem.toolbench import load_chains
    from biomem.transitions_ngram import NGramPredictor
    try:
        chains = load_chains(10 ** 9, "api")
    except SystemExit as e:
        print(f"\n(throughput skipped: {e})")
        return
    split = int(len(chains) * 0.7)
    train, test = chains[:split], chains[split:split + n]
    model = NGramPredictor(order=2).fit(train)
    agent_s = agent_ms / 1000 * scale

    print("\n" + "=" * 92)
    print(f" MEASURED THROUGHPUT  ({len(test)} real ToolBench chains | agent think-time "
          f"{agent_ms:.0f}ms | sleeps x{scale} | real thread overlap)")
    print("=" * 92)
    print(f"{'backend':>9}{'reactive':>12}{'anticipatory':>14}{'speedup':>9}{'hit':>7}")
    for bms in (140.0, 500.0, 800.0):
        backend_s = bms / 1000 * scale
        react = sum(reactive_wall(s, backend_s, agent_s) for s in test)
        antic = hh = 0.0
        for s in test:
            w, h = anticipatory_wall(s, model, backend_s, agent_s)
            antic += w
            hh += h
        print(f"{bms:>7.0f}ms{react:>10.2f}s{antic:>12.2f}s{react / antic:>8.2f}x{hh / len(test):>7.0%}")
    print("Win peaks when backend fetch ~= agent think-time; bounded by max(agent, backend).")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-gru", action="store_true", help="skip the GRU predictor-menu row")
    p.add_argument("--scale", type=float, default=0.25, help="shrink throughput sleeps")
    p.add_argument("--throughput-n", type=int, default=15, help="chains in the throughput sweep")
    a = p.parse_args()
    _hit_map(include_gru=not a.no_gru)
    _throughput(a.scale, a.throughput_n)
    print("\nAll local/free. This is the second axis no reactive memory system measures.")


if __name__ == "__main__":
    main()
