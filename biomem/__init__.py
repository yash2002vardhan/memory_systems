"""biomem — a biologically-inspired general memory layer for AI systems.

After Squire (2004), "Memory systems of the brain": memory is not one faculty but
several parallel systems with different dynamics, plus consolidation. This package
implements that as composable stores:

  episodic.py    EPISODIC  (hippocampal): one-shot, time-stamped events, hybrid recall
  semantic.py    SEMANTIC  (neocortical): facts consolidated from episodes, with
                           update-resolution (newer supersedes older)
  memory.py      MemorySystem facade: ingest -> (episodic + consolidate) ; answer
  procedural.py  PROCEDURAL(striatal):    workflow transitions -> anticipatory prefetch
                           (standalone; the Track-2 latency/throughput scoreboard)

The declarative stores (episodic+semantic), composed by MemorySystem, serve reactive
recall (Track 1). The procedural store serves anticipation — predict the next state,
prefetch its content off the critical path (Track 2). Reuses the transition/prefetch
machinery from `v9/` and the embedder from `v8/`.
"""
