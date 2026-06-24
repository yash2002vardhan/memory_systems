# v9 — anticipatory prefetch + BM25 (the final system)

A prediction-driven **prefetch layer** in front of a retriever. It doesn't store
content as "memory" — it remembers **how work flows** (state→state transitions) and
uses that to fetch content *before* the agent asks, so the next retrieval is a cache
hit instead of a blocking call.

```
agent finishes a step
  → classify state (activity + issue topic)
  → Markov predicts next state(s)           ← the memory: workflow transitions
  → prefetch BM25 content during think-time  ← off the critical path
  → next step arrives → cache hit (~0) or reactive fallback on a miss
```

- **Memory** = the transition counts (learned across sessions, decayed, blended
  personal+global). It powers *anticipation*, not content recall.
- **Content** = BM25 over the repo's own source. For code this beat dense
  embeddings, a Graphiti KG, and Supermemory in our evaluation.
- **Fully local**: in-memory transitions, repos cloned + chunked on demand. No
  Neo4j, Graphiti, Supermemory, or embeddings. Only the optional judge calls GPT.

## Files

| file | role |
|---|---|
| `datasets.py` | load SWE-smith / OpenHands trajectories → state sequences |
| `transitions.py` | `TransitionModel`: decayed counts, blended personal+global |
| `simulation.py` | `predict_entropy_adaptive` — next states, entropy-sized breadth |
| `prefetch.py` | `PrefetchCoordinator` — build/cache bundles, hits vs waste |
| `mem_store.py` | in-memory transition store (no DB) |
| `repo_store.py` | clone + chunk repos; `_BM25` lexical retrieval |
| `repo_facts.py` | `BM25RepoFacts` — BM25 content as a prefetch fact_source |
| `eval.py` | harness: latency / quality / judge / report |

## Run (from repo root, `.venv` active)

Needs `git` and `numpy`. The optional `--quality`/`--judge` phases use the GPT
judge (`~/.openai_key`). First run clones + chunks repos (cached afterwards).

```bash
.venv/bin/python -m v9.eval --latency swe --max-queries 150
.venv/bin/python -m v9.eval --quality swe --samples 40
.venv/bin/python -m v9.eval --judge   swe
.venv/bin/python -m v9.eval --report
```

`repos/`, `cache/`, `data/` are generated at runtime (git-ignored).

## Reference results (SWE-smith, BM25 content)

- hit rate **91.3%**, served from cache ~0.06ms vs ~6.6ms reactive
- served content usefulness **~7.6/10** (GPT judge)

The latency win scales with how slow the backend is: tiny vs local BM25, large vs
a remote/KG/Supermemory backend or across multi-agent handoffs where stalls stack.
