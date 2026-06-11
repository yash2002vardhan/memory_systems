"""Final generalization eval: an UNSEEN agent framework, two adaptation modes.

Dataset: nvidia/SWE-Hero-openhands-trajectories — real OpenHands agent
trajectories (different framework, different generating model, real repos)
the system has never been tuned on.

The experiment answers the product question directly: does kgmm adapt
without code changes?

- ZERO-CONFIG mode — states are the raw tool names the agent invoked
  (`execute_bash`, `str_replace_editor`, ...). This is exactly what a
  generic SDK hook would capture on any framework: no mapping written.
- MAPPED mode — the ~10-line canonical adapter a shipped framework plugin
  would contain (view->code_exploration, pytest->test_execution, ...).

If zero-config prediction holds near mapped prediction, the framework
adapts by itself; the mapping is dashboard polish, not a requirement.

Usage:
  python3 eval/v3/openhands_eval.py --download 200
  python3 eval/v3/openhands_eval.py --eval                 # both modes, local
  python3 eval/v3/openhands_eval.py --sm-ingest            # re-uploads to Supermemory!
  python3 eval/v3/openhands_eval.py --sm-run --max-queries 150
"""

import argparse
import json
import re
import statistics
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kgmm.extraction import RuleBasedExtractor
from kgmm.graph import GLOBAL, GraphStore
from kgmm.prefetch import PrefetchCoordinator, estimate_tokens
from kgmm.simulation import ForwardSimulator
from kgmm.transitions import TransitionModel, dedup_consecutive
from eval.v1.swe_eval import induce_ontology, bash_state
from eval.v1.supermemory_compare import api_key, sm_request, response_text, percentile

DATA_FILE = Path(__file__).parents[1] / "data" / "openhands.jsonl"
DATASET = "nvidia/SWE-Hero-openhands-trajectories"
ROWS_API = "https://datasets-server.huggingface.co/rows"
TRAIN_FRACTION = 0.7
GATE_P = 0.4
MIN_SEQUENCE = 5


# --- the entire "shipped adapter" for OpenHands (mapped mode) -----------------

def mapped_state(tool: str, cmd: str) -> str | None:
    if tool == "str_replace_editor":
        return "code_exploration" if cmd == "view" else "code_editing"
    if tool == "execute_bash":
        return bash_state(cmd)
    if tool == "browse":
        return "web_research"
    if tool == "finish":
        return "submission"
    return None  # `think` is a logging tool, not an action


def zeroconf_state(tool: str, cmd: str) -> str | None:
    return tool  # raw tool name: what a generic SDK hook sees on ANY framework


# --- download ------------------------------------------------------------------

def clean_issue(text: str) -> str:
    text = re.sub(r"<uploaded_files>.*?</uploaded_files>", " ", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    return " ".join(text.split())[:2000]


def download(n_rows: int) -> None:
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(DATA_FILE, "w") as out:
        for offset in range(0, n_rows, 20):
            params = urllib.parse.urlencode({
                "dataset": DATASET, "config": "default", "split": "train",
                "offset": offset, "length": min(20, n_rows - offset),
            })
            with urllib.request.urlopen(f"{ROWS_API}?{params}", timeout=120) as resp:
                payload = json.load(resp)
            for item in payload.get("rows", []):
                row = item["row"]
                messages = row["trajectory"]
                issue, steps = "", []
                for m in messages:
                    if m["role"] == "user" and not issue:
                        content = m.get("content")
                        issue = clean_issue(content if isinstance(content, str) else str(content))
                    if m["role"] != "assistant":
                        continue
                    text = m.get("content")
                    text = " ".join(text.split())[:300] if isinstance(text, str) else ""
                    for call in m.get("tool_calls") or []:
                        fn = call.get("function", {})
                        try:
                            args = json.loads(fn.get("arguments") or "{}")
                        except json.JSONDecodeError:
                            args = {}
                        steps.append({
                            "tool": fn.get("name", ""),
                            "cmd": str(args.get("command", ""))[:200],
                            "text": text,
                        })
                out.write(json.dumps({
                    "instance_id": row["instance_id"],
                    "repo": row["repo"],
                    "issue": issue,
                    "steps": steps,
                }) + "\n")
                written += 1
            print(f"  fetched {written}...")
    print(f"saved {written} OpenHands trajectories to {DATA_FILE}")


# --- shared loading ---------------------------------------------------------------

def load_split():
    raw = [json.loads(line) for line in open(DATA_FILE)]
    split = int(len(raw) * TRAIN_FRACTION)
    return raw[:split], raw[split:]


def sequence(t: dict, state_fn, extractor) -> list[str]:
    states = []
    primary = extractor.extract(t["issue"]).primary
    if primary:
        states.append(primary.name)
    for step in t["steps"]:
        s = state_fn(step["tool"], step["cmd"])
        if s:
            states.append(s)
    return dedup_consecutive(states)


# --- prediction eval (both modes) ----------------------------------------------

def eval_mode(name: str, state_fn, raw_train, raw_test, extractor) -> dict:
    store = GraphStore()
    model = TransitionModel(store)
    successor: Counter = Counter()
    seen: set = set()
    now = 1_780_000_000.0

    train_seqs = [(t["repo"], sequence(t, state_fn, extractor)) for t in raw_train]
    test_seqs = [(t["repo"], sequence(t, state_fn, extractor)) for t in raw_test]
    train_seqs = [(r, s) for r, s in train_seqs if len(s) >= MIN_SEQUENCE]
    test_seqs = [(r, s) for r, s in test_seqs if len(s) >= MIN_SEQUENCE]

    for i, (repo, seq) in enumerate(train_seqs):
        model.process_session(repo, seq, now=now + i * 600)
        successor.update(seq[1:])
        seen.update(seq)

    score: Counter = Counter()
    gate_fired = gate_hits = steps = 0
    clock = now + len(train_seqs) * 600
    for repo, seq in test_seqs:
        for i in range(len(seq) - 1):
            current, actual = seq[i], seq[i + 1]
            steps += 1
            probs = model.probabilities(repo, current, now=clock)
            ranked = sorted(probs, key=lambda x: -probs[x])
            score["top1"] += actual == (ranked[0] if ranked else None)
            score["top3"] += actual in ranked[:3]
            if ranked and probs[ranked[0]] >= GATE_P:
                gate_fired += 1
                gate_hits += actual in ranked[:3]
            uncond = [s for s, _ in successor.most_common(3)]
            score["u_top1"] += actual == (uncond[0] if uncond else None)
            score["u_top3"] += actual in uncond
            store.record_transition(repo, current, actual, now=clock)
            store.record_transition(GLOBAL, current, actual, now=clock)
            successor[actual] += 1
            seen.update((current, actual))
        store.increment_session_count(repo)
        clock += 600

    return {
        "mode": name, "transitions": steps, "states": len(seen),
        "top1": score["top1"] / steps, "top3": score["top3"] / steps,
        "u_top1": score["u_top1"] / steps, "u_top3": score["u_top3"] / steps,
        "gate_rate": gate_fired / steps,
        "gate_hit": gate_hits / max(gate_fired, 1),
        "cache_rate": gate_hits / steps,
    }


def run_eval() -> None:
    raw_train, raw_test = load_split()
    extractor = RuleBasedExtractor(induce_ontology([t["issue"] for t in raw_train]))
    print(f"trajectories: {len(raw_train)} train / {len(raw_test)} test\n")

    results = [
        eval_mode("zero-config", zeroconf_state, raw_train, raw_test, extractor),
        eval_mode("mapped", mapped_state, raw_train, raw_test, extractor),
    ]
    print(f"{'':<26}{'zero-config':>14}{'mapped':>12}")
    print("-" * 52)
    rows = [
        ("eval transitions", "transitions", "{}"), ("distinct states", "states", "{}"),
        ("markov top-1", "top1", "{:.1%}"), ("markov top-3", "top3", "{:.1%}"),
        ("uncond top-1 (baseline)", "u_top1", "{:.1%}"),
        ("uncond top-3 (baseline)", "u_top3", "{:.1%}"),
        ("gate fired", "gate_rate", "{:.1%}"), ("hit rate when fired", "gate_hit", "{:.1%}"),
        ("served from cache", "cache_rate", "{:.1%}"),
    ]
    for label, key, fmt in rows:
        print(f"{label:<26}{fmt.format(results[0][key]):>14}{fmt.format(results[1][key]):>12}")


# --- supermemory arm (mapped mode) ----------------------------------------------

def container(repo: str) -> str:
    return ("oh-" + re.sub(r"[^A-Za-z0-9_.-]", "-", repo))[:100]


def sm_ingest() -> None:
    key = api_key()
    raw_train, _ = load_split()
    uploaded = 0
    for t in raw_train:
        if not t["issue"]:
            continue
        try:
            sm_request("/v3/documents", {
                "content": f"GitHub issue in {t['repo']}:\n{t['issue']}",
                "containerTag": container(t["repo"]),
            }, key)
            uploaded += 1
        except RuntimeError as e:
            print(f"  SKIPPED: {e}")
        if uploaded % 25 == 0 and uploaded:
            print(f"  uploaded {uploaded}...")
    print(f"ingested {uploaded} train issues (containerTag prefix 'oh-'). "
          f"Wait ~2 min, then --sm-run.")


def sm_run(max_queries: int) -> None:
    key = api_key()
    raw_train, raw_test = load_split()
    extractor = RuleBasedExtractor(induce_ontology([t["issue"] for t in raw_train]))
    store = GraphStore()
    model = TransitionModel(store)
    now = 1_780_000_000.0
    for i, t in enumerate(raw_train):
        seq = sequence(t, mapped_state, extractor)
        if len(seq) >= MIN_SEQUENCE:
            model.process_session(t["repo"], seq, now=now + i * 600)
            for j, s in enumerate(seq):
                store.upsert_node(s, "activity", now=now + i * 600)
                if j == 0:
                    for follow in dict.fromkeys(seq[1:6]):
                        store.add_semantic_edge(s, "involves", follow, now=now + i * 600)
    simulator = ForwardSimulator(model)
    prefetcher = PrefetchCoordinator(store, min_probability=0.05)

    sm_lat, sm_tok, kg_lat, kg_tok = [], [], [], []
    kg_hits = handoffs = 0
    clock = now + len(raw_train) * 600
    for t in raw_test:
        seq = sequence(t, mapped_state, extractor)
        if len(seq) < MIN_SEQUENCE:
            continue
        texts = iter(s["text"] for s in t["steps"])
        prefetcher.prefetch([])
        for i, state in enumerate(seq):
            query = next(texts, "") or t["issue"][:300]
            if handoffs < max_queries:
                handoffs += 1
                data, seconds = sm_request("/v4/search", {
                    "q": query[:500], "containerTag": container(t["repo"]), "limit": 5,
                }, key)
                sm_lat.append(seconds * 1000)
                sm_tok.append(estimate_tokens(response_text(data)))
                time.sleep(0.05)
                t0 = perf_counter()
                bundle, hit = prefetcher.consume(state)
                kg_lat.append((perf_counter() - t0) * 1000)
                kg_tok.append(bundle.token_estimate)
                kg_hits += hit
            predictions = simulator.predict(t["repo"], state, k=3, min_probability=0.05, now=clock)
            prefetcher.prefetch(predictions)
            if i + 1 < len(seq):
                store.record_transition(t["repo"], state, seq[i + 1], now=clock)
                store.record_transition(GLOBAL, state, seq[i + 1], now=clock)
        store.increment_session_count(t["repo"])
        clock += 600
        if handoffs >= max_queries:
            break

    print(f"handoffs: {handoffs}\n")
    print(f"{'':<26}{'supermemory':>14}{'kgmm':>12}")
    print("-" * 52)
    print(f"{'avg latency / handoff':<26}{statistics.mean(sm_lat):>12.1f}ms{statistics.mean(kg_lat):>10.3f}ms")
    print(f"{'p95 latency':<26}{percentile(sm_lat, 95):>12.1f}ms{percentile(kg_lat, 95):>10.3f}ms")
    print(f"{'total blocking':<26}{sum(sm_lat) / 1000:>12.2f}s{sum(kg_lat) / 1000:>10.4f}s")
    print(f"{'avg tokens injected':<26}{statistics.mean(sm_tok):>14.0f}{statistics.mean(kg_tok):>12.0f}")
    print(f"\nkgmm prefetch hit rate: {kg_hits}/{handoffs} ({kg_hits / handoffs:.1%})")


# --- quality eval: Graphiti-backed kgmm bundles vs live Supermemory ----------
# (same blind-judge protocol as eval/v1/quality_eval.py --judge/--report)

def graphiti_ingest(max_episodes: int, skip: int = 0) -> None:
    import asyncio
    from datetime import datetime, timezone
    from graphiti_core.nodes import EpisodeType
    from eval.v2.graphiti_v2 import make_graphiti, group_id

    raw_train, raw_test = load_split()
    test_repos = {t["repo"] for t in raw_test[:15]}
    chosen = [t for t in raw_train if t["repo"] in test_repos][:max_episodes]
    chosen = list(enumerate(chosen))[skip:]  # resume support: keep original indices
    print(f"ingesting {len(chosen)} OpenHands train trajectories "
          f"(skipped {skip} already stored; group prefix 'oh-')")

    async def run():
        g = make_graphiti()
        await g.build_indices_and_constraints()
        for i, t in chosen:
            steps = [s["text"] for s in t["steps"] if s["text"]][:6]
            body = (f"Issue in {t['repo']}:\n{t['issue'][:800]}\n\n"
                    "How the agent resolved it:\n"
                    + "\n".join(f"- {s[:200]}" for s in steps))
            await g.add_episode(
                name=f"oh-{i}-{t['repo'][:40]}",
                episode_body=body,
                source=EpisodeType.text,
                source_description="OpenHands trajectory",
                reference_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
                group_id=group_id("oh-" + t["repo"]),
            )
            print(f"  [{i + 1}] {t['repo']}")
        await g.close()

    asyncio.get_event_loop().run_until_complete(run())
    print("graphiti ingest done")


def quality_collect(n_samples: int) -> None:
    from eval.v2.graphiti_v2 import GraphitiFacts, make_graphiti
    from eval.v1.quality_eval import SAMPLES_FILE, VERDICTS_FILE

    key = api_key()
    raw_train, raw_test = load_split()
    extractor = RuleBasedExtractor(induce_ontology([t["issue"] for t in raw_train]))
    store = GraphStore()
    model = TransitionModel(store)
    now = 1_780_000_000.0
    for i, t in enumerate(raw_train):
        seq = sequence(t, mapped_state, extractor)
        if len(seq) >= MIN_SEQUENCE:
            model.process_session(t["repo"], seq, now=now + i * 600)
    simulator = ForwardSimulator(model)
    facts = GraphitiFacts(make_graphiti())
    prefetcher = PrefetchCoordinator(store, min_probability=0.05, fact_source=facts)

    samples, hits, consumed = [], 0, 0
    clock = now + len(raw_train) * 600
    for t in raw_test:
        seq = sequence(t, mapped_state, extractor)
        if len(seq) < MIN_SEQUENCE:
            continue
        step_texts = [s["text"] for s in t["steps"]]
        facts.set_context("oh-" + t["repo"], t["issue"])
        prefetcher.prefetch([])
        for i, state in enumerate(seq):
            # some agent steps carry a tool call but no prose: fall back to the issue
            step_text = (step_texts[i - 1] if 0 < i <= len(step_texts) else "") or t["issue"][:300]
            if len(samples) < n_samples and i + 1 < len(seq):
                data, _ = sm_request("/v4/search", {
                    "q": step_text[:500], "containerTag": container(t["repo"]), "limit": 5,
                }, key)
                bundle, was_prefetched = prefetcher.consume(state)
                consumed += 1
                hits += was_prefetched
                next_steps = [s for s in step_texts[i:i + 2] if s]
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

    # archive the SWE-round files once, then write this round's samples
    for f, suffix in ((SAMPLES_FILE, "v2"), (VERDICTS_FILE, "v2")):
        archived = f.with_name(f.stem + f"_{suffix}" + f.suffix)
        if f.exists() and not archived.exists():
            f.rename(archived)
    with open(SAMPLES_FILE, "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    print(f"collected {len(samples)} samples -> {SAMPLES_FILE} (SWE round archived)")
    print(f"prefetch hit rate during collection: {hits}/{consumed} ({hits / consumed:.1%})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", type=int, metavar="N")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--sm-ingest", action="store_true")
    parser.add_argument("--sm-run", action="store_true")
    parser.add_argument("--graphiti-ingest", type=int, metavar="N")
    parser.add_argument("--skip", type=int, default=0, help="resume: episodes already ingested")
    parser.add_argument("--quality-collect", type=int, metavar="N")
    parser.add_argument("--max-queries", type=int, default=150)
    args = parser.parse_args()
    if args.download:
        download(args.download)
    elif args.eval:
        run_eval()
    elif args.sm_ingest:
        sm_ingest()
    elif args.sm_run:
        sm_run(args.max_queries)
    elif args.graphiti_ingest:
        graphiti_ingest(args.graphiti_ingest, skip=args.skip)
    elif args.quality_collect:
        quality_collect(args.quality_collect)
    else:
        sys.exit("pass --download N, --eval, --sm-ingest, --sm-run, "
                 "--graphiti-ingest N, or --quality-collect N")


if __name__ == "__main__":
    main()
