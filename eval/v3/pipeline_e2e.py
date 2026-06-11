"""End-to-end multi-agent pipeline: reactive vs anticipatory memory.

Everything is real: agents are live `claude -p` calls (haiku), retrieval is
live Graphiti hybrid search over the v2 Neo4j KG, tasks are held-out SWE
issues from repos the KG knows. The ONLY difference between arms is when
retrieval happens:

  reactive      agent_i ends -> extract state -> BLOCK on Graphiti -> agent_i+1
  anticipatory  while agent_i runs, predict its end-state via the transition
                model and prefetch Graphiti in a parallel thread;
                at handoff: hit -> start agent_i+1 immediately, miss -> cold query

Run:  .venv/bin/python eval/pipeline_e2e.py [--tasks 4]
"""

import argparse
import asyncio
import statistics
import subprocess
import sys
import threading
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kgmm.extraction import RuleBasedExtractor
from kgmm.simulation import ForwardSimulator
from eval.v1.swe_eval import load_trajectories, warm_up, induce_ontology
from eval.v2.graphiti_v2 import make_graphiti, group_id

STAGES = [
    ("Planner", "You are the planning agent. Read the issue and the memory context. "
                "Output a 3-bullet plan for fixing it. Max 60 words."),
    ("Investigator", "You are the investigation agent. Given the issue, the plan so far, "
                     "and the memory context, identify the likely root cause. Max 60 words."),
    ("Fixer", "You are the fix agent. Given the analysis so far and the memory context, "
              "propose the specific code fix. Max 60 words."),
    ("Verifier", "You are the verification agent. Given the proposed fix and the memory "
                 "context, state how to verify it and give a final summary. Max 60 words."),
]


def agent_call(role_prompt: str, task_text: str, context: str, prior: str) -> tuple[str, float]:
    prompt = (f"{role_prompt}\n\n## Issue\n{task_text[:1200]}\n\n"
              f"## Memory context\n{context or '(none)'}\n\n"
              f"## Pipeline so far\n{prior or '(start of pipeline)'}")
    t0 = perf_counter()
    result = subprocess.run(["claude", "-p", prompt, "--model", "haiku"],
                            capture_output=True, text=True, timeout=180)
    return result.stdout.strip(), perf_counter() - t0


class GraphitiQuery:
    """Thread-safe Graphiti client: one dedicated event loop on a background
    thread owns the bolt driver; callers (main thread and prefetch threads)
    submit coroutines to it. Avoids 'Future attached to a different loop'."""

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()

        async def _make():
            return make_graphiti()

        self.g = asyncio.run_coroutine_threadsafe(_make(), self.loop).result(30)

    def fetch(self, state: str, repo: str, issue: str) -> tuple[str, float]:
        query = f"{state.replace('_', ' ').replace(':', ' ')} — {issue[:250]}"
        t0 = perf_counter()
        for attempt in range(2):
            future = asyncio.run_coroutine_threadsafe(
                self.g.search(query, group_ids=[group_id(repo)], num_results=6), self.loop)
            try:
                results = future.result(timeout=60)
                break
            except TimeoutError:
                future.cancel()
                if attempt == 1:
                    results = []
        facts = "\n".join(e.fact for e in results if getattr(e, "fact", None))
        return facts, perf_counter() - t0


class SupermemoryQuery:
    """Reactive hosted backend: live /v4/search per fetch."""

    def __init__(self, prefix: str = "v3-"):
        from eval.v1.supermemory_compare import api_key
        self.key = api_key()
        self.prefix = prefix

    def fetch(self, state: str, repo: str, issue: str) -> tuple[str, float]:
        from eval.v1.supermemory_compare import sm_request, response_text
        from eval.v1.swe_eval import container
        query = f"{state.replace('_', ' ').replace(':', ' ')} — {issue[:250]}"
        t0 = perf_counter()
        try:
            data, _ = sm_request("/v4/search", {
                "q": query[:500], "containerTag": container(repo, self.prefix),
                "limit": 6,
            }, self.key)
        except RuntimeError:
            data = {}
        return response_text(data), perf_counter() - t0


def extract_state(extractor, text: str, fallback: str) -> str:
    primary = extractor.extract(text).primary
    return primary.name if primary else fallback


def run_task(task, *, anticipatory: bool, backend, simulator, extractor,
             scope="pipeline", record=None):
    """Returns (wall_seconds, blocking_retrieval_seconds, hits, handoffs)."""
    issue, repo = task["issue"], task["repo"]
    t_start = perf_counter()
    blocking = 0.0
    hits = handoffs = 0
    prior = ""
    # Workflow state = (stage, topic): each handoff is a real state change
    # even when the topic persists, so persistence is learnable.
    topic = extract_state(extractor, issue, fallback="error")
    state = f"{STAGES[0][0]}:{topic}"
    if record is not None:
        record.append(state)
    context, dt = backend.fetch(state, repo, issue)  # first fetch: cold in both arms
    blocking += dt

    for stage_idx, (role, role_prompt) in enumerate(STAGES):
        prefetched: dict = {}
        prefetch_thread = None
        if anticipatory:
            predictions = simulator.predict(scope, state, k=2, min_probability=0.05)

            def prefetch_worker(preds=predictions):
                for p in preds:
                    facts, _ = backend.fetch(p.node, repo, issue)
                    prefetched[p.node] = facts

            prefetch_thread = threading.Thread(target=prefetch_worker)
            prefetch_thread.start()

        output, agent_s = agent_call(role_prompt, issue, context, prior)
        prior = (prior + f"\n\n[{role}]\n{output}")[-3000:]

        if stage_idx == len(STAGES) - 1:
            break
        handoffs += 1
        topic = extract_state(extractor, output, fallback=topic)
        next_state = f"{STAGES[stage_idx + 1][0]}:{topic}"
        if record is not None:
            record.append(next_state)
        if anticipatory:
            prefetch_thread.join()  # normally finished long before the agent
            if next_state in prefetched:
                hits += 1
                context = prefetched[next_state]
            else:
                context, dt = backend.fetch(next_state, repo, issue)
                blocking += dt
        else:
            context, dt = backend.fetch(next_state, repo, issue)
            blocking += dt
        state = next_state

    return perf_counter() - t_start, blocking, hits, handoffs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=6,
                        help="train-issue pipeline runs to learn this pipeline's own transitions")
    parser.add_argument("--extractor", choices=["rules", "llm"], default="llm",
                        help="state extraction: regex rules (v2) or hybrid LLM (v3)")
    parser.add_argument("--backend", choices=["graphiti", "supermemory", "both"],
                        default="both")
    args = parser.parse_args()

    train, test = load_trajectories()
    raw_train_issues = [t["issue"] for t in train]
    extractor = RuleBasedExtractor(induce_ontology(raw_train_issues))
    if args.extractor == "llm":
        from kgmm.llm_extraction import HybridExtractor

        extractor = HybridExtractor(rules=extractor)
    store, model, _clock = warm_up(train)
    simulator = ForwardSimulator(model)
    backends = {}
    if args.backend in ("graphiti", "both"):
        backends["graphiti"] = GraphitiQuery()
    if args.backend in ("supermemory", "both"):
        backends["supermemory"] = SupermemoryQuery()
    boot_backend = backends.get("graphiti") or next(iter(backends.values()))

    # bootstrap: run the pipeline on TRAIN issues (repos the KG knows) and
    # learn transitions in the same state space the eval will extract from
    kg_repos = {t["repo"] for t in test[:12]}
    boot_tasks = [t for t in train if t["repo"] in kg_repos][: args.bootstrap]
    print(f"bootstrap: learning pipeline transitions from {len(boot_tasks)} train issues...")
    for i, task in enumerate(boot_tasks):
        seq: list = []
        run_task(task, anticipatory=False, backend=boot_backend, simulator=simulator,
                 extractor=extractor, record=seq)
        model.process_session("pipeline", seq)
        print(f"  bootstrap {i + 1}/{len(boot_tasks)}: states {' -> '.join(seq)}")

    tasks = test[: args.tasks]
    print(f"\n{args.tasks} tasks x {len(STAGES)} agents, "
          f"backends={list(backends)}, agents=claude haiku\n")

    results = {}
    for bname, backend in backends.items():
        for arm in ("reactive", "anticipatory"):
            walls, blocks, hits, handoffs = [], [], 0, 0
            for i, task in enumerate(tasks):
                wall, blocking, h, n = run_task(
                    task, anticipatory=(arm == "anticipatory"), backend=backend,
                    simulator=simulator, extractor=extractor)
                walls.append(wall)
                blocks.append(blocking)
                hits += h
                handoffs += n
                print(f"  {bname}/{arm:<13} task {i + 1} ({task['repo'][:28]}): "
                      f"{wall:6.1f}s wall, {blocking:5.2f}s blocked"
                      + (f", {h}/{n} hits" if arm == "anticipatory" else ""))
            results[(bname, arm)] = (sum(walls), sum(blocks), hits, handoffs)
            print()

    print("=" * 72)
    print(f"{'backend / arm':<28}{'wall':>9}{'blocked':>10}{'hit rate':>12}")
    for (bname, arm), (wall, block, hits, handoffs) in results.items():
        hr = f"{hits}/{handoffs}" if arm == "anticipatory" else "—"
        print(f"{bname + ' / ' + arm:<28}{wall:>8.1f}s{block:>9.2f}s{hr:>12}")
    for bname in backends:
        r, a = results[(bname, "reactive")], results[(bname, "anticipatory")]
        print(f"\n{bname}: blocking retrieval eliminated "
              f"{100 * (1 - a[1] / r[1]):.0f}% (hit rate {a[2]}/{a[3]})")
    if hasattr(extractor, "llm_calls"):
        print(f"\nextractor: {extractor.llm_calls} LLM calls, "
              f"{len(extractor.registry)} canonical states")
    print("\nnote: wall-clock includes live LLM agent calls (variance several "
          "seconds per call); 'blocked on retrieval' is the controlled metric.")


if __name__ == "__main__":
    main()
