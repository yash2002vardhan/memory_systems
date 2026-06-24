"""Anticipatory prefetch + BM25 repo-code content — the final system.

A prediction-driven prefetch layer that sits in front of a retriever: classify the
agent's state, predict the next state(s) with a Markov transition model, and
prefetch BM25 content for them during the agent's think-time, so the next
retrieval is a cache hit instead of a blocking call. Fully local — no Neo4j,
Graphiti, Supermemory, or embeddings.

Read order (see README.md):
  1. datasets.py     SWE-smith + OpenHands loaders -> {repo, states, texts, issue}
  2. transitions.py  states -> decayed transition counts (the Markov layer)
  3. simulation.py   counts -> predicted next states (entropy-sized breadth)
  4. prefetch.py     predictions -> cached context bundles
  5. mem_store.py    in-memory transition store (no DB)
  6. repo_store.py   clone + chunk repos; BM25 retrieval (the content backend)
  7. repo_facts.py   BM25 content as a prefetch fact_source
  8. eval.py         the harness: latency, quality, judge, report
"""
