"""Head-to-head: kgmm (anticipatory, local) vs Supermemory (reactive, hosted)
on the same real transcript dataset.

Both systems see the same temporal split as predict_eval:
- TRAIN sessions are ingested into each system's own store
  (Supermemory: /v3/documents, one document per session, containerTag =
  project; kgmm: nodes/semantic edges + transition learning).
- TEST sessions are replayed chronologically. Every *user message* is a
  handoff where context must be delivered:
    - Supermemory arm: blocking POST /v4/search with the message text —
      wall-clock latency + tokens of returned memories.
    - kgmm arm: PrefetchCoordinator.consume(state) — cache hit if the
      previous step's prediction was right (prefetch built off the critical
      path), cold local build otherwise. Tokens = bundle size.

NOTE this compares *architectures end-to-end*, so Supermemory's number
includes a network round-trip and ours doesn't: that asymmetry IS the claim
(anticipation moves retrieval off the critical path entirely; a hosted
reactive API can't), but read the results with that in mind. Retrieval
*quality* is not compared here — Supermemory does open-content semantic
recall that kgmm's v1 bundles don't attempt.

Usage:
  export SUPERMEMORY_API_KEY=sm_...   (or put the key in ~/.supermemory_key)
  python3 eval/supermemory_compare.py --ingest     # one-time upload of train data
  python3 eval/supermemory_compare.py --run        # the comparison
  python3 eval/supermemory_compare.py --run --max-queries 100
"""

# import argparse  # COMMENTED OUT (not in tested v3): only used by the D1 CLI below
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# COMMENTED OUT (not in tested v3): imports below served only the D1
# (personal-transcript) comparison, which is inactive.
# from kgmm.extraction import RuleBasedExtractor
# from kgmm.graph import GLOBAL, GraphStore
# from kgmm.prefetch import PrefetchCoordinator, estimate_tokens
# from kgmm.simulation import ForwardSimulator
# from kgmm.transitions import TransitionModel
# from eval.common.transcripts import parse_sessions, state_events

API_BASE = "https://api.supermemory.ai"
TRAIN_FRACTION = 0.7
MIN_SEQUENCE = 3
SEARCH_LIMIT = 5
MAX_QUERY_CHARS = 500


# --- Supermemory client (stdlib only) ----------------------------------------

def api_key() -> str:
    key = os.environ.get("SUPERMEMORY_API_KEY", "").strip()
    if not key:
        key_file = Path.home() / ".supermemory_key"
        if key_file.exists():
            key = key_file.read_text().strip()
    if not key:
        sys.exit("No API key. export SUPERMEMORY_API_KEY=... or write it to ~/.supermemory_key")
    return key


def sm_request(path: str, payload: dict, key: str, retries: int = 2) -> tuple[dict, float]:
    """POST JSON, return (response, wall_seconds). Retries on 429/5xx."""
    body = json.dumps(payload).encode()
    request = urllib.request.Request(
        API_BASE + path,
        data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(retries + 1):
        t0 = perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=60) as resp:
                return json.loads(resp.read()), perf_counter() - t0
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < retries:
                time.sleep(2 * (attempt + 1))
                continue
            detail = e.read().decode(errors="replace")[:300]
            raise RuntimeError(f"Supermemory API error {e.code} on {path}: {detail}") from e
        except (TimeoutError, urllib.error.URLError, OSError) as e:
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
                continue
            raise RuntimeError(f"Supermemory API unreachable on {path}: {e}") from e
    raise AssertionError("unreachable")


def response_text(data: dict) -> str:
    """Pull retrieved memory text out of the search response, shape-tolerantly."""
    parts = []
    for result in data.get("results", []) or []:
        if isinstance(result, str):
            parts.append(result)
            continue
        for field in ("memory", "summary", "content", "text"):
            value = result.get(field)
            if isinstance(value, str) and value:
                parts.append(value)
                break
        for chunk in result.get("chunks", []) or []:
            if isinstance(chunk, dict) and isinstance(chunk.get("content"), str):
                parts.append(chunk["content"])
    return "\n".join(parts)


# --- COMMENTED OUT (not in tested v3): D1 dataset split, Supermemory ingest, and kgmm warm-up for the personal-transcript run; v3 keeps only the API client (api_key/sm_request/response_text) and percentile() ---
# # --- shared dataset ----------------------------------------------------------
#
# def load_split():
#     extractor = RuleBasedExtractor()
#     sessions = parse_sessions()
#     sequenced = [(s, state_events(s, extractor)) for s in sorted(sessions, key=lambda s: s.start)]
#     sequenced = [(s, ev) for s, ev in sequenced if len(ev) >= MIN_SEQUENCE]
#     split = int(len(sequenced) * TRAIN_FRACTION)
#     return extractor, sequenced[:split], sequenced[split:]
#
#
# # --- ingest ------------------------------------------------------------------
#
# def ingest(key: str) -> None:
#     _, train, _ = load_split()
#     uploaded = 0
#     for session, _events in train:
#         messages = [e.text[:500] for e in session.events if e.kind == "user"][:80]
#         if not messages:
#             continue
#         content = (
#             f"Coding session in project {session.project}.\n"
#             + "\n".join(f"- {m}" for m in messages)
#         )[:12000]
#         try:
#             sm_request("/v3/documents", {
#                 "content": content,
#                 "containerTag": session.project[:100],
#                 "customId": session.session_id[:100],
#             }, key)
#         except RuntimeError as e:
#             print(f"  SKIPPED {session.project}/{session.session_id[:8]}: {e}")
#             continue
#         uploaded += 1
#         print(f"  uploaded {session.project}/{session.session_id[:8]} ({len(messages)} msgs)")
#     print(f"\ningested {uploaded} train sessions. Indexing is async — "
#           f"wait a couple of minutes before --run.")
#
#
# # --- comparison run ----------------------------------------------------------
#
# def build_kgmm(train, extractor):
#     store = GraphStore()
#     model = TransitionModel(store)
#     for session, events in train:
#         for e in session.events:
#             if e.kind != "user":
#                 continue
#             extraction = extractor.extract(e.text)
#             for entity in extraction.entities:
#                 store.upsert_node(entity.name, entity.type, now=e.timestamp)
#             for rel in extraction.relationships:
#                 store.add_semantic_edge(rel.source, rel.type, rel.target, now=e.timestamp)
#         model.process_session(session.project, [e.state for e in events], now=events[-1].timestamp)
#     return store, model
#
#
def percentile(values, p):
    return statistics.quantiles(values, n=100)[p - 1] if len(values) >= 2 else values[0]


# --- COMMENTED OUT (not in tested v3): D1 comparison run + CLI; the v3 system uses eval/v1/swe_eval.py and eval/v3/pipeline_e2e.py instead ---
# def run(key: str, max_queries: int) -> None:
#     extractor, train, test = load_split()
#     store, model = build_kgmm(train, extractor)
#     simulator = ForwardSimulator(model)
#     # Cache the full top-3 (min_probability low, not 0.4): prefetch is built
#     # off the critical path and token-budgeted, so caching breadth is cheap.
#     # A 0.4 per-node gate keeps only dominant activity states and misses
#     # every topic-level prediction at user handoffs.
#     prefetcher = PrefetchCoordinator(store, min_probability=0.05)
#
#     sm_latency, sm_tokens = [], []
#     kg_latency, kg_tokens, kg_hits = [], [], 0
#     handoffs = 0
#
#     for session, events in test:
#         prefetcher.prefetch([])  # session boundary: clear any stale cache
#         for i, ev in enumerate(events):
#             if ev.kind == "user" and handoffs < max_queries:
#                 handoffs += 1
#                 # --- Supermemory: blocking reactive search ---
#                 data, seconds = sm_request("/v4/search", {
#                     "q": " ".join(ev.text.split())[:MAX_QUERY_CHARS],
#                     "containerTag": session.project[:100],
#                     "limit": SEARCH_LIMIT,
#                 }, key)
#                 sm_latency.append(seconds * 1000)
#                 sm_tokens.append(estimate_tokens(response_text(data)))
#                 time.sleep(0.05)  # pace the API politely
#
#                 # --- kgmm: consume prefetch cache (or cold local build) ---
#                 t0 = perf_counter()
#                 bundle, was_prefetched = prefetcher.consume(ev.state)
#                 kg_latency.append((perf_counter() - t0) * 1000)
#                 kg_tokens.append(bundle.token_estimate)
#                 kg_hits += was_prefetched
#
#             # advance the anticipatory layer (off the critical path)
#             predictions = simulator.predict(
#                 session.project, ev.state, k=3,
#                 min_probability=prefetcher.min_probability, now=ev.timestamp,
#             )
#             prefetcher.prefetch(predictions)
#             if i + 1 < len(events):  # prequential learning, same as predict_eval
#                 store.record_transition(session.project, ev.state, events[i + 1].state, now=ev.timestamp)
#                 store.record_transition(GLOBAL, ev.state, events[i + 1].state, now=ev.timestamp)
#         store.increment_session_count(session.project)
#
#     print(f"handoffs evaluated (user messages in held-out sessions): {handoffs}\n")
#     print(f"{'':<28}{'supermemory':>14}{'kgmm':>14}")
#     print("-" * 56)
#     print(f"{'avg latency / handoff':<28}{statistics.mean(sm_latency):>12.1f}ms"
#           f"{statistics.mean(kg_latency):>12.3f}ms")
#     print(f"{'p50 latency':<28}{statistics.median(sm_latency):>12.1f}ms"
#           f"{statistics.median(kg_latency):>12.3f}ms")
#     print(f"{'p95 latency':<28}{percentile(sm_latency, 95):>12.1f}ms"
#           f"{percentile(kg_latency, 95):>12.3f}ms")
#     print(f"{'total blocking time':<28}{sum(sm_latency) / 1000:>12.2f}s"
#           f"{sum(kg_latency) / 1000:>12.4f}s")
#     print(f"{'avg tokens injected':<28}{statistics.mean(sm_tokens):>14.0f}"
#           f"{statistics.mean(kg_tokens):>14.0f}")
#     print(f"\nkgmm prefetch hit rate: {kg_hits}/{handoffs} ({kg_hits / handoffs:.1%}) — "
#           f"hits were built off the critical path before the message arrived")
#     print(f"prefetch stats: {prefetcher.stats.prefetched_bundles} bundles built, "
#           f"{prefetcher.stats.wasted_bundles} never consumed")
#     print("\ncaveats: supermemory latency includes network RTT (that is the "
#           "architectural point, but note it); retrieval *quality* is not compared.")
#
#
# def main() -> None:
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--ingest", action="store_true")
#     parser.add_argument("--run", action="store_true")
#     parser.add_argument("--max-queries", type=int, default=200)
#     args = parser.parse_args()
#     key = api_key()
#     if args.ingest:
#         ingest(key)
#     elif args.run:
#         run(key, args.max_queries)
#     else:
#         sys.exit("pass --ingest first, then --run")
#
#
# if __name__ == "__main__":
#     main()
