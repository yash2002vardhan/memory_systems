"""KGMM v8 — self-contained snapshot of the v8 system and its evaluation.

This folder is a *reading copy*: it contains only the code paths that the v8
experiment actually exercises, extracted from the main tree and trimmed of the
v1–v7 machinery, so the whole system can be read top-to-bottom without chasing
imports across `kgmm/` and `eval/v1..v3/`.

What v8 IS (relative to v7): the retrieval design is identical (v6 relevance
floor + v7 step granularity with a rolling task vector); the single change is
the *prefetch breadth policy* — `ForwardSimulator.predict_entropy_adaptive`
sizes how many bundles to prefetch by the entropy of the predicted-next-state
distribution (1 when peaked, up to 3 when diffuse), lifting live hit rate to
91.3% / 92.7%.

Read order (see README.md for the guided tour):
  1. ontology.py        what a "state" is
  2. extraction.py      text  -> states
  3. transitions.py     states -> transition probabilities (the Markov layer)
  4. simulation.py      probabilities -> predicted next states (v8 lever here)
  5. prefetch.py        predictions -> cached context bundles
  6. unified_graph.py   the novel retrieval: anchors, floor (v6), steps (v7)
  7. embedder.py / supermemory.py / graphiti_backend.py   external backends
  8. datasets.py        SWE-smith + OpenHands loaders
  9. eval.py            the holistic harness that wires it all together
 10. breadth_sweep.py   the offline sweep that chose v8's policy
"""
