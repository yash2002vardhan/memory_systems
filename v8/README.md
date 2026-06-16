# KGMM v8 — self-contained reading copy

This folder is a **standalone snapshot of the v8 system and its evaluation**,
extracted so you can read the whole thing top-to-bottom without jumping across
`kgmm/` and `eval/v1..v3/`. It imports **nothing** from those trees — every
file here is on v8's actual call path, with the v1–v7-only machinery removed and
the explanatory comments kept.

> It reuses two things from the main repo at runtime: the already-downloaded raw
> datasets (`eval/data/swe_smith.jsonl`, `eval/data/openhands.jsonl`) and the
> results/verdicts directory (`eval/data/holistic_*`). Nothing else.

## What v8 is

v8 is **v7 plus one change**. The retrieval design is identical to v7:

- **v6 relevance floor** — anchor episodes are ranked by similarity to the
  current task; content is only served if the best episode clears 0.68.
- **v7 step granularity + rolling task vector** — within the floor-passing
  episodes, the most task-similar *steps* (re-embedded from the agent's latest
  output each handoff) become the bundle content.

The single v8 change is the **prefetch breadth policy**: instead of a fixed
cumulative-coverage cut, breadth is sized by the **entropy of the predicted
next-state distribution** (1 bundle when the prediction is peaked, up to 3 when
it's diffuse). This lifted the live prefetch **hit rate to 91.3% (SWE-smith)
and 92.7% (OpenHands)** — the first prediction-layer gain since v4 — at the
cost of ~5 points more speculative waste (an accepted trade: wasted bundles
cost off-critical-path compute, misses cost on-path latency).

That one change lives in `simulation.py :: predict_entropy_adaptive`, and the
sweep that chose it is `breadth_sweep.py`.

## Read in this order

| # | File | What it covers |
|---|------|----------------|
| 1 | `ontology.py` | what a Markov "state" is (just the types; v8 induces its ontology from data) |
| 2 | `extraction.py` | text → states (deterministic rule matcher over the induced ontology) |
| 3 | `transitions.py` | states → transition probabilities — **the Markov layer** (probabilities = normalized decayed counts) |
| 4 | `simulation.py` | probabilities → predicted next states — **the v8 lever is here** |
| 5 | `prefetch.py` | predictions → cached context bundles; hit/waste accounting |
| 6 | `unified_graph.py` | **the novel retrieval**: `UnifiedGraph` (Neo4j store), `StateLinker`, `GraphWalkFacts` (anchors + floor + steps) |
| 7 | `embedder.py`, `supermemory.py`, `graphiti_backend.py` | the three external backends |
| 8 | `datasets.py` | SWE-smith + OpenHands loaders; ontology induction; `load_dataset()` |
| 9 | `eval.py` | the holistic harness that wires it all together (the v8 entry point) |
| 10 | `breadth_sweep.py` | the offline policy sweep that selected the entropy policy |

## How the pieces connect at run time

```
                          datasets.load_dataset(ds)
                                    │  {repo, states, texts, issue}
                                    ▼
   eval.replay()  ── per handoff ──────────────────────────────────────────┐
        │                                                                   │
        │  walker.update_task(step_text)         (v7 rolling vector; off-path)
        │                                                                   │
        │  Supermemory /v4/search  ◄── reactive baseline (blocking)         │
        │                                                                   │
        │  prefetcher.consume(state) ──► cache HIT (≈0ms) or reactive build │
        │                                                                   │
        │  simulator.predict_entropy_adaptive(...)   ◄── v8 breadth policy  │
        │        └─► prefetcher.prefetch(predictions)                       │
        │                 └─► GraphWalkFacts(state)  ◄── the retriever      │
        │                          ├ anchors ranked by task-sim + floor (v6)│
        │                          ├ most task-similar STEPS (v7)           │
        │                          └ link-walk / text-search fallback       │
        │                                                                   │
        └─► record_transition(...)   ◄── prequential: learn AFTER predicting┘
```

`UnifiedGraph` is the one Neo4j store holding all of it: `:State` nodes +
`:LEADS_TO` transition edges (the Markov layer) alongside Graphiti's `:Episodic`
content, `:StateAnchor` bridges, and `:Step` nodes (the retrieval layer).

## Verify it reproduces what we measured

**The fastest, surest check is the offline breadth sweep** — it needs no API
keys, no Supermemory, no embeddings (only the Neo4j transition counts), and it
is **deterministic**, so it must reproduce the published numbers exactly. This
is the right "is this the same system?" test:

```bash
.venv/bin/python v8/breadth_sweep.py
```

Expected table (must match to the row):

```
========== swe (150 measured handoffs) ==========
policy                 built  hits   hit%  waste  waste%
baseline cov=.80         276   129  86.0%    147   53.3%   <- reproduces v7
entropy .45/.80 (v8)     327   137  91.3%    190   58.1%   <- the v8 policy
...
========== oh (150 measured handoffs) ==========
baseline cov=.80         353   135  90.0%    218   61.8%   <- reproduces v7
entropy .45/.80 (v8)     392   139  92.7%    253   64.5%   <- the v8 policy
```

If the `baseline cov=.80` rows match v7 and `entropy .45/.80` shows 91.3% /
92.7%, the extracted code path is provably identical to the main tree.
(`breadth_sweep.py` wipes + rebuilds the Markov layer from the train split — the
same reset a real run needs — so run the `--wipe-markov` + `--build` steps below
before any live `--latency` run afterward.)

**Full live reproduction** (needs API keys + the ingested Neo4j graph) should
land on:

| | SWE-smith | OpenHands |
|---|---|---|
| prefetch hit rate | **91.3%** | **92.7%** |
| bundles built / wasted | 327 / 189 (58%) | 392 / 253 (65%) |
| anchors / fallbacks / floor_rejects | 220 / 120 / 114 | 402 / 0 / 0 |
| with_steps (all served bundles) | 220 | 402 |
| avg served latency | ~54 ms | ~1 ms |
| quality (Claude / GPT, carried from v7) | 6.08·6.83, 38–2 | 2.41·2.75, 27–5 / 19–20 |

Hit rate, bundles, and the anchor/floor/step counters are the **stable**
fidelity signals — they should match closely. Absolute Supermemory latency and
the exact judge scores drift run-to-run (hosted-API variance + judge
non-determinism), so don't expect those to the decimal.

## Running it

All commands from the repo root, using the project venv (where `neo4j`,
`graphiti-core`, `openai` live). Needs the `kgmm-neo4j` Docker container up
(`bolt://localhost:7688`) and keys in `~/.openai_key` / `~/.supermemory_key`.

```bash
# 0. (data already present in eval/data; only if you need to refetch)
.venv/bin/python v8/eval.py --download-swe 300
.venv/bin/python v8/eval.py --download-oh 200

# 1. offline breadth sweep — no API calls; reproduces the policy choice
.venv/bin/python v8/breadth_sweep.py

# 2. content already ingested in Neo4j from the v7/v8 runs. To rebuild fresh:
#    .venv/bin/python v8/eval.py --wipe-neo4j
#    .venv/bin/python v8/eval.py --ingest swe   # + --ingest oh   (Graphiti + SM)

# 3. reset the Markov layer (the sweep wrote test transitions) and rebuild
.venv/bin/python v8/eval.py --wipe-markov
.venv/bin/python v8/eval.py --build swe
.venv/bin/python v8/eval.py --build oh

# 4. the live experiment (150 handoffs/dataset vs Supermemory)
.venv/bin/python v8/eval.py --latency swe
.venv/bin/python v8/eval.py --latency oh
.venv/bin/python v8/eval.py --report
```

> **Note:** `--latency` overwrites `eval/data/holistic_latency_*.json`, the same
> files the main `eval/v4/holistic_eval.py` writes — this reading copy and the
> original produce identical results because the code paths are the same. The
> `--report` quality rows come from v7's blind-judge verdicts (carried over,
> because breadth changes only *which* bundles are built, never their content).

## Relationship to the main tree

This folder is a derived copy for understanding; the canonical, paper-cited code
remains `kgmm/` + `eval/v4/holistic_eval.py` + `eval/v4/breadth_sweep.py`. Each
file here notes what it was trimmed from. If you change behavior, change the main
tree — or keep the two in sync deliberately.
