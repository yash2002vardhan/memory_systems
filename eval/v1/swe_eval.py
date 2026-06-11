"""Public-data replication on real SWE-agent trajectories.

Dataset: SWE-bench/SWE-smith-trajectories (5,017 trajectories of SWE-agent +
Claude 3.7 Sonnet solving GitHub issues; tool split). Each trajectory is one
"session": the issue statement, then a sequence of agent tool actions —
exactly the agent-handoff state chains the framework targets.

State mapping (agent actions -> Markov states):
- str_replace_editor view        -> code_exploration
- str_replace_editor create/edit -> code_editing
- bash: tests / find,grep,cat / pip / git / python script -> test_execution /
  code_exploration / dependency_install / git_operations / script_execution
- submit                         -> submission
- the issue text                 -> topic state via RuleBasedExtractor (if any)

Scopes: the repo is the "user" (personal transitions), global across repos.

Usage:
  python3 eval/swe_eval.py --download 300     # fetch + cache trajectories
  python3 eval/swe_eval.py --eval             # local prediction metrics
  python3 eval/swe_eval.py --supermemory-ingest
  python3 eval/swe_eval.py --supermemory-run --max-queries 150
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
from eval.v1.supermemory_compare import api_key, sm_request, response_text, percentile

DATA_FILE = Path(__file__).parent.parent / "data" / "swe_smith.jsonl"
ROWS_API = "https://datasets-server.huggingface.co/rows"
DATASET = "SWE-bench/SWE-smith-trajectories"
TRAIN_FRACTION = 0.7
GATE_P = 0.4

_EXPLORE_RE = re.compile(r"^\s*(find|grep|cat|ls|head|tail|tree|rg|wc)\b")
_TEST_RE = re.compile(r"pytest|py\.test|unittest|tox\b")
_INSTALL_RE = re.compile(r"pip3? install|uv add|poetry add")
_GIT_RE = re.compile(r"\bgit\b")


def bash_state(command: str) -> str:
    command = command.strip().lower()
    if _TEST_RE.search(command):
        return "test_execution"
    if _EXPLORE_RE.match(command):
        return "code_exploration"
    if _INSTALL_RE.search(command):
        return "dependency_install"
    if _GIT_RE.search(command):
        return "git_operations"
    return "script_execution"


def step_state(tool: str, cmd: str) -> str | None:
    if tool == "str_replace_editor":
        return "code_exploration" if cmd == "view" else "code_editing"
    if tool == "bash":
        return bash_state(cmd)
    if tool == "submit":
        return "submission"
    return None


# --- download ------------------------------------------------------------------

def download(n_rows: int) -> None:
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(DATA_FILE, "w") as out:
        for offset in range(0, n_rows, 100):
            params = urllib.parse.urlencode({
                "dataset": DATASET, "config": "default", "split": "tool",
                "offset": offset, "length": min(100, n_rows - offset),
            })
            with urllib.request.urlopen(f"{ROWS_API}?{params}", timeout=120) as resp:
                payload = json.load(resp)
            for item in payload.get("rows", []):
                row = item["row"]
                messages = json.loads(row["messages"])
                issue = ""
                steps = []
                for m in messages:
                    if m["role"] == "user" and not issue:
                        content = m.get("content")
                        if isinstance(content, list):
                            issue = " ".join(
                                b.get("text", "") for b in content if isinstance(b, dict)
                            )
                        else:
                            issue = str(content or "")
                        # keep only the actual GitHub issue, not the agent's
                        # prompt-template wrapper around it
                        match = re.search(r"<pr_description>(.*?)</pr_description>",
                                          issue, re.DOTALL)
                        if match:
                            issue = match.group(1)
                    if m["role"] != "assistant":
                        continue
                    text = m.get("content")
                    text = text if isinstance(text, str) else ""
                    for call in m.get("tool_calls") or []:
                        fn = call.get("function", {})
                        try:
                            args = json.loads(fn.get("arguments") or "{}")
                        except json.JSONDecodeError:
                            args = {}
                        steps.append({
                            "tool": fn.get("name", ""),
                            "cmd": str(args.get("command", ""))[:200],
                            "text": " ".join(text.split())[:300],
                        })
                out.write(json.dumps({
                    "instance_id": row["instance_id"],
                    "repo": row["instance_id"].split(".")[0],
                    "resolved": row.get("resolved"),
                    "issue": " ".join(issue.split())[:2000],
                    "steps": steps,
                }) + "\n")
                written += 1
            print(f"  fetched {written} trajectories...")
    print(f"saved {written} trajectories to {DATA_FILE}")


# --- data-driven ontology induction -------------------------------------------

CODE_NOISE = set(
    """the and for with this that from not are was were has have can will would
    should could when where what which while these those there here other some
    all any each only also just like make made using used use get got set new
    you your they their our its his her been being than then them how why does
    did doing done into over under after before about above below between
    self def return none true false value values object type types item items
    result results list dict args kwargs params method methods function functions
    class classes call calls line lines code file files repository issue problem
    expected actual behavior example following seems work works working correctly
    output input test tests testing case cases instead trying tried error_msg
    print import data name names key keys way need bug fix""".split()
)

PROBLEM_RE = re.compile(
    r"error|exception|fail|invalid|incorrect|wrong|crash|broken|unexpected|"
    r"missing|leak|conflict|infinite|regression|traceback"
)
IDENTIFIER_RE = re.compile(r"^[a-z_][a-z0-9_]*$")


def induce_ontology(train_issues: list[str], min_df: int = 4, max_nodes: int = 100):
    """Mine ontology nodes from TRAIN issues only (no test leakage).

    Document frequency over unigrams + bigrams; type assignment is heuristic:
    error-ish terms -> problem, identifier-ish terms -> technology, else concept.
    """
    from kgmm.ontology import OntologyNode

    df: Counter = Counter()
    for issue in train_issues:
        text = issue.lower()
        words = [w.strip("_.-") for w in re.findall(r"[a-z_][a-z0-9_.-]{2,}", text)]
        words = [w for w in words if w and w not in CODE_NOISE and len(w) < 30]
        grams = set(words)
        grams.update(f"{a} {b}" for a, b in zip(words, words[1:]))
        df.update(grams)

    # ceiling guards against shared boilerplate; floor against one-off noise
    max_df = max(min_df, int(0.4 * len(train_issues)))
    candidates = [(term, n) for term, n in df.most_common() if min_df <= n <= max_df]
    kept: list[str] = []
    for term, n in candidates:
        if len(kept) >= max_nodes:
            break
        if " " not in term and any(term in big for big in kept if " " in big):
            continue
        kept.append(term)

    nodes = []
    for term in kept:
        if PROBLEM_RE.search(term):
            type_ = "problem"
        elif re.search(r"[_.\-\d]", term.replace(" ", "")):
            # identifier-shaped = appeared in code-like form; plain English
            # prose terms make meaningless states and are dropped
            type_ = "technology"
        else:
            continue
        nodes.append(OntologyNode(term.replace(" ", "_").replace(".", "_"), type_, (term,)))
    return tuple(nodes)


# --- shared loading ---------------------------------------------------------------

def load_raw():
    raw = []
    with open(DATA_FILE) as f:
        for line in f:
            raw.append(json.loads(line))
    split = int(len(raw) * TRAIN_FRACTION)
    return raw[:split], raw[split:]


def to_trajectory(t: dict, extractor: RuleBasedExtractor) -> dict | None:
    states = []
    primary = extractor.extract(t["issue"]).primary
    if primary:
        states.append(primary.name)
    step_texts = []
    for step in t["steps"]:
        state = step_state(step["tool"], step["cmd"])
        if state:
            states.append(state)
            step_texts.append(step["text"] or step["cmd"])
    if len(dedup_consecutive(states)) < 3:
        return None
    return {"repo": t["repo"], "states": states, "texts": step_texts, "issue": t["issue"]}


def load_trajectories():
    """Induce the ontology from train issues, then sequence both splits with it."""
    raw_train, raw_test = load_raw()
    ontology = induce_ontology([t["issue"] for t in raw_train])
    extractor = RuleBasedExtractor(ontology)
    train = [x for x in (to_trajectory(t, extractor) for t in raw_train) if x]
    test = [x for x in (to_trajectory(t, extractor) for t in raw_test) if x]

    topic_cov_train = sum(extractor.extract(t["issue"]).primary is not None for t in train)
    topic_cov_test = sum(extractor.extract(t["issue"]).primary is not None for t in test)
    print(f"induced ontology: {len(ontology)} nodes from {len(raw_train)} train issues")
    print(f"issue topic-state coverage: train {topic_cov_train}/{len(train)}, "
          f"test {topic_cov_test}/{len(test)}")
    return train, test


def warm_up(train):
    store = GraphStore()
    model = TransitionModel(store)
    now = 1_770_000_000.0
    activity_types = {s: "activity" for s in (
        "code_exploration", "code_editing", "test_execution", "script_execution",
        "dependency_install", "git_operations", "submission",
    )}
    for i, t in enumerate(train):
        ts = now + i * 600
        for j, state in enumerate(t["states"]):
            store.upsert_node(state, activity_types.get(state, "problem"), now=ts)
            # topic state precedes the workflow that resolved it: record what
            # handling this bug type involved, as prefetchable semantic facts
            if j == 0 and state not in activity_types:
                for follow in dict.fromkeys(t["states"][1:6]):
                    store.add_semantic_edge(state, "involves", follow, now=ts)
        model.process_session(t["repo"], t["states"], now=ts)
    return store, model, now + len(train) * 600


# --- local prediction eval -----------------------------------------------------

def run_eval() -> None:
    train, test = load_trajectories()
    print(f"trajectories: {len(train)} train / {len(test)} test")
    lengths = [len(dedup_consecutive(t['states'])) for t in train + test]
    print(f"avg states per trajectory: {sum(lengths) / len(lengths):.1f}\n")

    store, model, clock = warm_up(train)
    successor_freq: Counter = Counter()
    seen: set[str] = set()
    for t in train:
        seq = dedup_consecutive(t["states"])
        successor_freq.update(seq[1:])
        seen.update(seq)

    score = {m: Counter() for m in ("markov", "uncond", "previous")}
    gate_fired = gate_hits = steps = 0
    rand1 = rand3 = 0.0

    for t in test:
        seq = dedup_consecutive(t["states"])
        repo = t["repo"]
        for i in range(len(seq) - 1):
            current, actual = seq[i], seq[i + 1]
            steps += 1
            probs = model.probabilities(repo, current, now=clock)
            ranked = sorted(probs, key=lambda x: -probs[x])
            score["markov"]["top1"] += actual == (ranked[0] if ranked else None)
            score["markov"]["top3"] += actual in ranked[:3]
            if ranked and probs[ranked[0]] >= GATE_P:
                gate_fired += 1
                gate_hits += actual in ranked[:3]
            uncond = [s for s, _ in successor_freq.most_common(3)]
            score["uncond"]["top1"] += actual == (uncond[0] if uncond else None)
            score["uncond"]["top3"] += actual in uncond
            score["previous"]["top1"] += actual == (seq[i - 1] if i > 0 else None)
            rand1 += 1 / len(seen)
            rand3 += min(3, len(seen)) / len(seen)
            store.record_transition(repo, current, actual, now=clock)
            store.record_transition(GLOBAL, current, actual, now=clock)
            successor_freq[actual] += 1
            seen.update((current, actual))
        store.increment_session_count(repo)
        clock += 600

    print(f"eval transitions: {steps}")
    print(f"{'method':<12} {'top-1':>8} {'top-3':>8}")
    print("-" * 30)
    print(f"{'markov':<12} {score['markov']['top1'] / steps:>7.1%} {score['markov']['top3'] / steps:>7.1%}")
    print(f"{'uncond':<12} {score['uncond']['top1'] / steps:>7.1%} {score['uncond']['top3'] / steps:>7.1%}")
    print(f"{'previous':<12} {score['previous']['top1'] / steps:>7.1%} {'—':>8}")
    print(f"{'random':<12} {rand1 / steps:>7.1%} {rand3 / steps:>7.1%}")
    print(f"\ngate (p >= {GATE_P}): fired {gate_fired}/{steps} ({gate_fired / steps:.1%}), "
          f"hit rate when fired {gate_hits / max(gate_fired, 1):.1%}")
    print(f"overall served-from-cache: {gate_hits / steps:.1%}")


# --- supermemory comparison ------------------------------------------------------

def container(repo: str, prefix: str = "") -> str:
    return (prefix + re.sub(r"[^A-Za-z0-9_.-]", "-", repo))[:100]


def sm_ingest(prefix: str = "") -> None:
    key = api_key()
    train, _ = load_trajectories()
    uploaded = 0
    for t in train:
        if not t["issue"]:
            continue
        try:
            sm_request("/v3/documents", {
                "content": f"GitHub issue in {t['repo']}:\n{t['issue']}",
                "containerTag": container(t["repo"], prefix),
            }, key)
            uploaded += 1
        except RuntimeError as e:
            print(f"  SKIPPED {t['repo']}: {e}")
        if uploaded % 25 == 0 and uploaded:
            print(f"  uploaded {uploaded}...")
    print(f"ingested {uploaded} train issues. Wait ~2 min for indexing, then --supermemory-run.")


def sm_run(max_queries: int) -> None:
    key = api_key()
    train, test = load_trajectories()
    store, model, clock = warm_up(train)
    simulator = ForwardSimulator(model)
    prefetcher = PrefetchCoordinator(store, min_probability=0.05)

    sm_lat, sm_tok, kg_lat, kg_tok = [], [], [], []
    kg_hits = handoffs = 0

    for t in test:
        seq = dedup_consecutive(t["states"])
        texts = iter(t["texts"])
        repo = t["repo"]
        prefetcher.prefetch([])
        for i, state in enumerate(seq):
            query = next(texts, "") or t["issue"][:300]
            if handoffs < max_queries:
                handoffs += 1
                data, seconds = sm_request("/v4/search", {
                    "q": query[:500], "containerTag": container(repo), "limit": 5,
                }, key)
                sm_lat.append(seconds * 1000)
                sm_tok.append(estimate_tokens(response_text(data)))
                time.sleep(0.05)

                t0 = perf_counter()
                bundle, was_prefetched = prefetcher.consume(state)
                kg_lat.append((perf_counter() - t0) * 1000)
                kg_tok.append(bundle.token_estimate)
                kg_hits += was_prefetched

            predictions = simulator.predict(repo, state, k=3, min_probability=0.05, now=clock)
            prefetcher.prefetch(predictions)
            if i + 1 < len(seq):
                store.record_transition(repo, state, seq[i + 1], now=clock)
                store.record_transition(GLOBAL, state, seq[i + 1], now=clock)
        store.increment_session_count(repo)
        clock += 600
        if handoffs >= max_queries:
            break

    print(f"agent-step handoffs evaluated: {handoffs}\n")
    print(f"{'':<28}{'supermemory':>14}{'kgmm':>14}")
    print("-" * 56)
    print(f"{'avg latency / handoff':<28}{statistics.mean(sm_lat):>12.1f}ms{statistics.mean(kg_lat):>12.3f}ms")
    print(f"{'p50 latency':<28}{statistics.median(sm_lat):>12.1f}ms{statistics.median(kg_lat):>12.3f}ms")
    print(f"{'p95 latency':<28}{percentile(sm_lat, 95):>12.1f}ms{percentile(kg_lat, 95):>12.3f}ms")
    print(f"{'total blocking time':<28}{sum(sm_lat) / 1000:>12.2f}s{sum(kg_lat) / 1000:>12.4f}s")
    print(f"{'avg tokens injected':<28}{statistics.mean(sm_tok):>14.0f}{statistics.mean(kg_tok):>14.0f}")
    print(f"\nkgmm prefetch hit rate: {kg_hits}/{handoffs} ({kg_hits / handoffs:.1%})")
    print(f"prefetch stats: {prefetcher.stats.prefetched_bundles} built, "
          f"{prefetcher.stats.wasted_bundles} never consumed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", type=int, metavar="N")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--supermemory-ingest", action="store_true")
    parser.add_argument("--supermemory-run", action="store_true")
    parser.add_argument("--max-queries", type=int, default=150)
    parser.add_argument("--prefix", default="", help="containerTag prefix (e.g. v3-)")
    args = parser.parse_args()
    if args.download:
        download(args.download)
    elif args.eval:
        run_eval()
    elif args.supermemory_ingest:
        sm_ingest(args.prefix)
    elif args.supermemory_run:
        sm_run(args.max_queries)
    else:
        sys.exit("pass --download N, --eval, --supermemory-ingest, or --supermemory-run")


if __name__ == "__main__":
    main()
