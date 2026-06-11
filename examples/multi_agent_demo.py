# ============================================================================
# COMMENTED OUT -- NOT PART OF THE TESTED V3 SYSTEM
# v1 synthetic demo built on the Memory facade and the hand-written
# coding ontology. Superseded by the real-data v3 pipeline
# (eval/v3/pipeline_e2e.py).
# Kept for reference; uncomment to restore.
# ============================================================================

# """Multi-agent pipeline demo: anticipatory memory at agent handoffs.
#
# The hypothesis: in a multi-agent pipeline every handoff normally costs a
# blocking retrieval round-trip. If memory can predict the next state while
# the upstream agent is still running, the handoff becomes a cache hit.
#
# Setup:
# 1. TRAINING — replay historical developer sessions (two users) so the graph
#    learns workflow transitions (django models → migration conflict → --fake …).
# 2. PIPELINE — a *fresh* agent team (zero personal sessions, so predictions
#    run entirely on the blended global prior) works a ticket through
#    Planner → Coder → Tester → Debugger → Reviewer. Each handoff retrieves
#    context for the new agent's state.
#
# We compare:
# - latency: blocking retrieval per handoff vs prefetch-cache hits
# - tokens: probability-budgeted bundles vs naively injecting the full graph
#
# Run:  python3 examples/multi_agent_demo.py
# """
#
# import sys
# import time
# from pathlib import Path
#
# sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
#
# from kgmm import Memory
# from kgmm.prefetch import estimate_tokens
#
# RETRIEVAL_MS = 250.0  # typical KG + vector hybrid retrieval round-trip
# CACHE_HIT_MS = 2.0    # reading an already-built bundle from memory
#
# # Historical workflows observed across the team. Each list is one session's
# # message stream; the extractor turns it into a state sequence.
# TRAINING_SESSIONS = [
#     [
#         "working on the django models for billing",
#         "hitting a migration conflict after pulling main",
#         "fixed it with migrate --fake",
#         "now running the unit tests",
#     ],
#     [
#         "adding celery tasks for invoice generation",
#         "celery worker can't reach redis",
#         "getting connection refused from redis",
#         "added retry with backoff on startup",
#     ],
#     [
#         "building the api endpoints for the billing service",
#         "requests are failing with auth failure 401",
#         "looks like jwt expired - token expired errors in the logs",
#         "implemented the refresh token flow",
#     ],
#     [
#         "this slow query is killing the dashboard",
#         "found an n+1 query in the serializer",
#         "switched to select_related to eager load",
#         "latency optimization looks good now",
#     ],
#     [
#         "ci keeps failing with a flaky test",
#         "decided to mock the api for the payment provider",
#         "test suite is green now",
#     ],
# ]
#
#
# def train(memory: Memory, clock: float) -> float:
#     for round_ in range(6):
#         for user in ("dev_a", "dev_b"):
#             for session in TRAINING_SESSIONS:
#                 for msg in session:
#                     memory.update(msg, user_id=user, now=clock)
#                     clock += 60.0
#                 memory.end_session(user_id=user, now=clock)
#                 clock += 3600.0
#     return clock
#
#
# # The ticket: same migration workflow, executed by a pipeline of agents.
# PIPELINE = [
#     ("Planner",  "plan: update the django models to add the discounts table"),
#     ("Coder",    "applied the model change, but makemigrations shows a migration conflict with main"),
#     ("Debugger", "resolved with migrate --fake after verifying schema state"),
#     ("Tester",   "running the unit tests on the branch"),
# ]
#
#
# def run_pipeline(memory: Memory, clock: float) -> None:
#     naive_tokens_per_handoff = sum(
#         estimate_tokens(f)
#         for node in memory.store.nodes
#         for f in memory.prefetcher.build_bundle(node).facts
#     )
#
#     print(f"{'agent':<10} {'state':<22} {'retrieval':<12} {'latency':>9} {'tokens':>7}")
#     print("-" * 66)
#     anticipatory_ms = baseline_ms = smart_tokens = 0.0
#     hits = 0
#     for agent, message in PIPELINE:
#         result = memory.update(message, user_id="agent_team", now=clock)
#         clock += 30.0
#         hit = result.context_was_prefetched
#         hits += hit
#         latency = CACHE_HIT_MS if hit else RETRIEVAL_MS
#         anticipatory_ms += latency
#         baseline_ms += RETRIEVAL_MS
#         tokens = result.context.token_estimate if result.context else 0
#         smart_tokens += tokens
#         print(
#             f"{agent:<10} {result.primary or '-':<22} "
#             f"{'prefetch HIT' if hit else 'cold fetch':<12} {latency:>7.0f}ms {tokens:>7}"
#         )
#         if result.predictions:
#             preds = ", ".join(f"{p.node} (p={p.probability:.2f})" for p in result.predictions)
#             print(f"{'':<10} └─ prefetching for: {preds}")
#     memory.end_session(user_id="agent_team", now=clock)
#
#     handoffs = len(PIPELINE)
#     print("\n=== results ===")
#     print(f"handoffs: {handoffs}, prefetch hits: {hits} "
#           f"({100 * hits / handoffs:.0f}% — first handoff is always cold)")
#     print(f"blocking retrieval latency : {baseline_ms:>7.0f}ms (reactive baseline)")
#     print(f"with anticipatory prefetch : {anticipatory_ms:>7.0f}ms "
#           f"({100 * (1 - anticipatory_ms / baseline_ms):.0f}% reduction)")
#     print(f"context tokens per handoff : {naive_tokens_per_handoff} (naive full-graph dump) "
#           f"vs {smart_tokens / handoffs:.0f} avg (probability-budgeted bundles)")
#
#
# def main() -> None:
#     memory = Memory(prediction_depth=1)
#     clock = time.time() - 14 * 86_400  # training happened over the last two weeks
#
#     print("training on", len(TRAINING_SESSIONS) * 12, "historical sessions...\n")
#     clock = train(memory, clock)
#
#     print("multi-agent pipeline (fresh team — predictions use the global prior):\n")
#     run_pipeline(memory, time.time())
#
#
# if __name__ == "__main__":
#     main()
