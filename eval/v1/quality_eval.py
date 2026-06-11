"""Quality-per-token eval: whose retrieved context actually helps?

Latency and token *counts* are measured by supermemory_compare/swe_eval; this
measures what those tokens are worth. At each held-out agent handoff we
capture both systems' contexts plus the ground truth (what the agent actually
did next), then a blind LLM judge scores each context's usefulness for that
next step. Contexts are labeled A/B in randomized order — the judge never
sees system names.

Metrics: mean usefulness (0-10), win/tie rates, usefulness per 100 tokens.

The judge runs through `claude -p` (headless Claude Code), so it needs no API
key — it bills the local Claude subscription.

Usage:
  python3 eval/quality_eval.py --collect 40    # live Supermemory searches
  python3 eval/quality_eval.py --judge         # blind LLM judging
  python3 eval/quality_eval.py --report
"""

import argparse
import json
import random
import subprocess
import sys
# import time  # COMMENTED OUT (not in tested v3): only used by collect() below
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kgmm.prefetch import estimate_tokens
# COMMENTED OUT (not in tested v3): imports below served only collect(),
# the v1-content sample collection, superseded by eval/v2/graphiti_v2.py --collect.
# from kgmm.prefetch import PrefetchCoordinator
# from kgmm.simulation import ForwardSimulator
# from kgmm.graph import GLOBAL
# from kgmm.transitions import dedup_consecutive
# from eval.v1.supermemory_compare import api_key, sm_request, response_text
# from eval.v1.swe_eval import load_trajectories, warm_up

SAMPLES_FILE = Path(__file__).parent.parent / "data" / "quality_samples.jsonl"
VERDICTS_FILE = Path(__file__).parent.parent / "data" / "quality_verdicts.jsonl"


# --- COMMENTED OUT (not in tested v3): v1-content sample collection (graph-statistics bundles); superseded by eval/v2/graphiti_v2.py --collect, which feeds the same judge/report below ---
# # --- collect -------------------------------------------------------------------
#
# def collect(n_samples: int) -> None:
#     key = api_key()
#     train, test = load_trajectories()
#     store, model, clock = warm_up(train)
#     simulator = ForwardSimulator(model)
#     prefetcher = PrefetchCoordinator(store, min_probability=0.05)
#
#     samples = []
#     for t in test:
#         seq = dedup_consecutive(t["states"])
#         texts = t["texts"]
#         prefetcher.prefetch([])
#         for i, state in enumerate(seq):
#             step_text = texts[i - 1] if 0 < i <= len(texts) else t["issue"][:300]
#             if len(samples) < n_samples and i + 1 < len(seq):
#                 data, _ = sm_request("/v4/search", {
#                     "q": step_text[:500], "containerTag": t["repo"], "limit": 5,
#                 }, key)
#                 sm_context = response_text(data)[:2000]
#                 bundle, _was = prefetcher.consume(state)
#                 next_steps = [s for s in texts[i:i + 2] if s]
#                 samples.append({
#                     "repo": t["repo"],
#                     "issue": t["issue"][:600],
#                     "current_state": state,
#                     "current_step": step_text[:400],
#                     "actual_next": " | ".join(next_steps)[:600] or seq[i + 1],
#                     "sm_context": sm_context,
#                     "kg_context": bundle.render()[:2000],
#                 })
#                 time.sleep(0.05)
#
#             predictions = simulator.predict(t["repo"], state, k=3,
#                                             min_probability=0.05, now=clock)
#             prefetcher.prefetch(predictions)
#             if i + 1 < len(seq):
#                 store.record_transition(t["repo"], state, seq[i + 1], now=clock)
#                 store.record_transition(GLOBAL, state, seq[i + 1], now=clock)
#         store.increment_session_count(t["repo"])
#         clock += 600
#         if len(samples) >= n_samples:
#             break
#
#     SAMPLES_FILE.parent.mkdir(parents=True, exist_ok=True)
#     with open(SAMPLES_FILE, "w") as f:
#         for s in samples:
#             f.write(json.dumps(s) + "\n")
#     print(f"collected {len(samples)} samples -> {SAMPLES_FILE}")
#
#
# --- judge ---------------------------------------------------------------------

JUDGE_PROMPT = """\
You are evaluating two memory systems for coding agents. An agent working on
a GitHub issue is at a specific step; each system retrieved context to help
it with what comes next. You know what the agent actually did next — judge
how useful each context would have been for that.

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


def judge() -> None:
    samples = [json.loads(line) for line in open(SAMPLES_FILE)]
    rng = random.Random(42)
    verdicts = []
    for i, s in enumerate(samples):
        kg_first = rng.random() < 0.5
        context_a = s["kg_context"] if kg_first else s["sm_context"]
        context_b = s["sm_context"] if kg_first else s["kg_context"]
        prompt = JUDGE_PROMPT.format(
            issue=s["issue"], current_step=s["current_step"],
            actual_next=s["actual_next"],
            context_a=context_a or "(empty)", context_b=context_b or "(empty)",
        )
        result = subprocess.run(
            ["claude", "-p", prompt, "--model", "sonnet"],
            capture_output=True, text=True, timeout=120,
        )
        try:
            text = result.stdout.strip()
            payload = json.loads(text[text.index("{"):text.rindex("}") + 1])
            kg_score = payload["score_a"] if kg_first else payload["score_b"]
            sm_score = payload["score_b"] if kg_first else payload["score_a"]
        except (ValueError, KeyError) as e:
            print(f"  sample {i}: judge output unparseable ({e}), skipping")
            continue
        verdicts.append({
            "kg_score": kg_score, "sm_score": sm_score,
            "kg_tokens": estimate_tokens(s["kg_context"]),
            "sm_tokens": estimate_tokens(s["sm_context"]),
            "reason": payload.get("reason", ""),
        })
        print(f"  sample {i}: kgmm={kg_score} supermemory={sm_score}")
    with open(VERDICTS_FILE, "w") as f:
        for v in verdicts:
            f.write(json.dumps(v) + "\n")
    print(f"\n{len(verdicts)} verdicts -> {VERDICTS_FILE}")


# --- report ----------------------------------------------------------------------

def report() -> None:
    verdicts = [json.loads(line) for line in open(VERDICTS_FILE)]
    n = len(verdicts)
    kg = [v["kg_score"] for v in verdicts]
    sm = [v["sm_score"] for v in verdicts]
    kg_wins = sum(a > b for a, b in zip(kg, sm))
    sm_wins = sum(b > a for a, b in zip(kg, sm))
    kg_tok = sum(v["kg_tokens"] for v in verdicts) or 1
    sm_tok = sum(v["sm_tokens"] for v in verdicts) or 1

    print(f"samples judged: {n}\n")
    print(f"{'':<30}{'supermemory':>13}{'kgmm':>10}")
    print("-" * 53)
    print(f"{'mean usefulness (0-10)':<30}{sum(sm) / n:>13.2f}{sum(kg) / n:>10.2f}")
    print(f"{'wins':<30}{sm_wins:>13}{kg_wins:>10}   (ties {n - kg_wins - sm_wins})")
    print(f"{'avg tokens / context':<30}{sm_tok / n:>13.0f}{kg_tok / n:>10.0f}")
    print(f"{'usefulness per 100 tokens':<30}{100 * sum(sm) / sm_tok:>13.2f}{100 * sum(kg) / kg_tok:>10.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", type=int, metavar="N")
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.collect:
        sys.exit("collect() is commented out (v1-only); use eval/v2/graphiti_v2.py --collect")
    elif args.judge:
        judge()
    elif args.report:
        report()
    else:
        sys.exit("pass --collect N, --judge, or --report")


if __name__ == "__main__":
    main()
