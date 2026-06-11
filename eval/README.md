# Experiments — version guide

The core library (`../kgmm/`) is shared by all versions: v2 and v3 are layers
on top of it, not rewrites. Each version folder holds the experiments that
introduced and tested that layer.

> **Code state:** only the tested v3 closure is active. Inactive (commented
> out in place, marked `COMMENTED OUT`): `common/transcripts.py`,
> `v1/coverage_report.py`, `v1/predict_eval.py`, the D1 half of
> `v1/supermemory_compare.py` (its API client stays active — v3 imports it),
> and `v1/quality_eval.py`'s `collect()` (superseded by `v2/graphiti_v2.py
> --collect`; the judge/report stay active). Historical D1 results below are
> kept for the record.

```
common/   shared transcript parsing (Claude Code .jsonl -> state sequences)
data/     cached datasets + experiment outputs (SWE trajectories, judge verdicts)
v1/       core system: rule-based extraction, transition learning, prefetch
v2/       + Graphiti/Neo4j semantic content backend
v3/       + LLM state extraction, live multi-agent pipeline
```

## v1 — the anticipation layer (rule-based, stdlib-only)

The Markov transition layer over the in-memory graph, with regex/ontology
state extraction. Run order:

| script | what it does | headline result |
|---|---|---|
| `coverage_report.py` | parse own Claude Code transcripts, measure ontology coverage | 8.8% → 59.1% after ontology expansion + tool-call states |
| `predict_eval.py` | predict-then-reveal next-state eval vs baselines (D1, human sessions) | top-3 66.2%; 33.4% of handoffs servable from cache |
| `swe_eval.py` | same on public SWE-agent trajectories (D2); ontology *induced* from train split | top-1 81.1%, top-3 97.9%; **96.4% served from cache** |
| `supermemory_compare.py` | live head-to-head vs Supermemory API on D1 | SM ~1.2s/handoff vs prefetch ~0ms; hit rate 47.5% |
| `quality_eval.py` | blind LLM-judged context quality (collect/judge/report) | **v1 lost 17–22** (1.68 vs 3.17) — content too thin |

The v1 quality loss is the motivation for v2.

## v2 — real content under the same prediction layer

`graphiti_v2.py` — ingests resolved trajectories into a Graphiti/Neo4j KG
(LLM entity extraction) and plugs it into the prefetcher via the
`fact_source` seam (`kgmm/prefetch.py`). The prediction layer is unchanged.

Re-judged with the same blind protocol: **kgmm wins 36–4** (4.60 vs 2.45),
usefulness/100tok 2.86 vs 2.45, hit rate held at 87.5%.

Needs: `kgmm-neo4j` Docker container (bolt://localhost:7688) and
`OPENAI_API_KEY` (or `~/.openai_key`). Install deps in `.venv`
(`graphiti-core`).

## v3 — live pipeline + LLM state extraction

- `../kgmm/llm_extraction.py` — `HybridExtractor`: rule fast-path, gpt-4.1-mini
  for novel prose, embedding-based state normalization with a shared canon
  (paraphrases collapse to one state).
- `pipeline_e2e.py` — live 4-agent pipeline (Planner→Investigator→Fixer→Verifier,
  real `claude -p` calls) with reactive vs anticipatory arms over both
  backends (Graphiti + Supermemory).

Result: mechanism works end-to-end; Supermemory reactive blocking 3.2×
Graphiti's (replicated); but live hit rate plateaus at **25%** with prose
states and ≤22 bootstrap runs vs 93% with structured states — the measured
operating envelope. Design rule derived: agents should emit structured state.

## Reproducing

```bash
# v1 (no keys needed except supermemory_compare/quality)
python3 eval/v1/predict_eval.py
python3 eval/v1/swe_eval.py --download 300 && python3 eval/v1/swe_eval.py --eval

# v2 (Neo4j + OpenAI key)
.venv/bin/python eval/v2/graphiti_v2.py --ingest 60
.venv/bin/python eval/v2/graphiti_v2.py --collect 40
python3 eval/v1/quality_eval.py --judge && python3 eval/v1/quality_eval.py --report

# v3 (everything above + Supermemory key)
.venv/bin/python eval/v3/pipeline_e2e.py --tasks 4 --bootstrap 22 --backend both
```

Full writeup with all tables/figures: `../paper/kgmm_paper.tex`.
