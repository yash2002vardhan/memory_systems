# KG-Markov Memory System — Technical Brief for Claude Code

## Project Overview

Build a novel LLM memory system that combines a **Knowledge Graph (KG)** with **Markov Chain transition probabilities** to create anticipatory, proactive memory retrieval. The core insight: instead of retrieving memory *after* a user asks, the system *predicts* what context will be needed next and prefetches it before the user's next message.

This sits as a layer on top of existing KG infrastructure (specifically Graphiti by Zep, Apache 2.0), adding transition edges that no current memory system implements.

---

## The Core Idea in One Paragraph

Every current memory system (Zep, Mem0, Supermemory) is **reactive** — the user's query triggers retrieval. This system adds a **push layer**: KG nodes double as Markov states, and transition edges between nodes encode the probability of moving from one state to the next based on observed session history. When a user message activates a node, the system walks forward throuigh-probability transition edges and prefetches context for predicted future states — before the user's next message arrives.

---

## Why KG Nodes Are Natural Markov States

This is the key architectural insight that makes the system elegant:

- **Traditional Markov chains**: defining "states" is hard — requires manual ontology or clustering
- **KG-native approach**: nodes ARE the states. Entity extraction (which the KG does anyway) solves state definition for free
- **Entity resolution** (deduplicating "migration conflict" vs "migrations failing" into one node) IS state normalization — solved as a side effect of KG construction
- **No separate state space needed** — the KG ontology emerges from the data

---

## Two Edge Types on One Graph

The unified graph has nodes serving dual purpose, with two edge types coexisting:

```
Semantic edges   → what is true
                   [Arjun] --uses--> [Django]
                   [Migration_Conflict] --resolved_by--> [fake_flag]

Transition edges → whaollow (Markov probabilities)
                   [Django_Models] --leads_to(p=0.67, n=12)--> [Migration_Conflict]
                   [Django_Models] --leads_to(p=0.33, n=6)-->  [API_Endpoints]
                   [Celery_Tasks]  --leads_to(p=1.0,  n=18)--> [Redis_Connection]
```

Same nodes. Same graph. Two edge types. No separate system to sync.

---

## Full System Architecture

```
New message arrives
        │
        ▼
┌─────────────────────────────────────┐
│   Entity + Relationship Extraction  │  ← LLM call (small/fast model)
│   Output: candidate nodes + edges   │    
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│   Entity Resolution                 │───────────────────────────────────┐
│   Primary Node Selection            │  ← one node = current Markov state
│   Priority: problem nodes >         │    represents "where the user is"
│   tech nodes > generic nodes        │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│   Markov Forward Walk               │  ← follow transition edges
│   Sample top-k next states by       │    by probability
│   transition probability            │
└──────────────┬──────────────────────┘
               │
               ▼
┌────────────────────────────────â──────────────────────────────────┘
```

---

## Transition Probability Mechanics

### How probabilities are computed

```python
from collections import defaultdict

# stored on KG edges
transition_counts = defaultdict(lambda: defaultdict(int))

def process_session(node_sequence):
    """
    node_sequence: ordered, consecutive-deduplicated
    list of primary nodes per session
    e.g. [Django_Models, Migration_Conflict, fake_flag]
    """
    for i in range(len(node_sequence) - 1):
        source = node_sequence[i]
        target = node_sequence[i + 1]
        transition_counts[source][target] += 1

def get_transition_probabilities(source_node):
    counts = transition_counts[source_node]
    total = sum(counts.values())
    if total == 0:
        return {}
    return {target: count / total for target, count in counts.items()}
```

Probabilities emerge from counting. No model training. No GPU.

### Session sequence extraction rules


2. **Consecutive deduplication**: compress [A, A, B, B, B, C] → [A, B, C]
3. **Primary node per message**: prefer problem nodes > tech nodes > generic
4. **Minimum useful observations**: ~5-7 per transition pair before probability stabilizes

### Cold start — blended probability model

```python
def blended_probability(source, target, user_id, user_session_count):
    lambda_w = min(1.0, user_session_count / 20)
    # 0 sessions  → pure global prior
    # 10 sessions → 50/50 blend
    # 20 sessions → pure personal

    p_personal = personal_counts[user_id][source][target] / \
                 sum(personal_counts[user_id][source].values() or [1])

    p_global = global_counts[source][target] / \
               sum(global_counts[source].values() or [1])

    return lambda_w * p_personal + (1 - lambda_w) * p_global
```

---

## Entity Extraction Pipeline

This is the most critical component — bad extraction = wrong states = wrong predictions.

### Required properties
- **Consistency**: same conceps to same node across sessions/phrasings
- **Domain calibration**: granularity appropriate to domain (not too coarse, not too fine)
- **Relationship typing**: meaningful edge types (resolved_by, caused_by, requires) not generic (related_to)
- **Noise rejection**: not everything in a message deserves a node

### Extraction prompt pattern

```python
EXTRACTION_PROMPT = """
Extract entities and relationships from this message.

Return JSON only:
{
  "entities": [
    {"name": "...", "type": "technology|problem|resolution|concept", "confidence": 0.0-1.0}
  ],
  "relationships": [
    {"source": "...", "type": "resolved_by|caused_by|requires|uses|part_of", "target": "..."}
  ]
}

Message: {message}

Rules:
- Entity names should be specific but reusable (e.g. "celery_tasks" not "celery task retry infinite loop")
- Only extract entities with confidence > 0.7
- Only extract relationships with clear semantic meaning
- Do not extract generic filler entities
"""
```

### Entity resolution (state normalization)

```python
def normalize_entity(candidate_name, candidate_embedding, registry, threshold=0.85):
    for existing_name, data in registry.items():
        similarity = cosine_similarity(candidate_embedding, data["embedding"])
        if similarity > threshold:
            return existing_name  # merge into existing node
    # genuinely new entity
    registry[candidate_name] = {
        "embedding": candidate_embedding,
        "count": 1
    }
    return candidate_name
```

**The resolution threshold (0.85) is the most important hyperparameter in the system.**
- Too high → everything merges, coarse states, weak transitions
- Too low → node explosion, sparse transitions, weak predictions

---

## Technology Stack

### Recommended

| Compon| Choice | Reason |
|---|---|---|
| Graph store | Neo4j | Used by both Zep and Mem0; native vector + BM25 indexes |
| KG construction | Graphiti (Apache 2.0) | Open source, handles extraction/resolution/temporal edges |
| Embedding model | text-embedding-3-small | Fast, cheap, sufficient for entity resolution |
| Extraction LLM | claude-haiku / gpt-4o-mini | Low latency, low cost per message |
| Transition storage | Neo4j edge properties | count, probability, last_updated on each transition edge |
| Vector similarity | Neo4j vector index | Avoid separate vector DB, keep everything in one store |

### What to build on top of Graphiti

Graphiti handles: entity extraction, entity resolution, semantic edges, temporal metadata, hybrid retrieval.

You add:
1. **Transition edge writer** — process sessions, increment edge counts, renormalize probilities
2. **Forward simulation engine** — given current node, walk transition edges, return top-k next states
3. **Prefetch coordinator** — fetch semantic context for predicted nodes, inject into context window
4. **Global prior builder** — aggregate transition counts across all users for cold start

---

## What Existing Systems Do vs. What This Adds

| Capability | Zep/Graphiti | Mem0 | This System |
|---|---|---|---|
| KG construction | ✅ | ✅ | ✅ (uses Graphiti) |
| Entity resolution | ✅ | ✅ | ✅ (uses Graphiti) |
| Temporal edges | ✅ | Partial | ✅ |
| Semantic retrieval | ✅ | ✅ | ✅ |
| Reactive retrieval | ✅ | ✅ | ✅ |
| **Transition probability edges** | ❌ | ❌ | ✅ **novel** |
| **Forward state simulation** | ❌ | ❌ | ✅ **novel** |
| **Anticipatory prefetch** |earning** | ❌ | ❌ | ✅ **novel** |

---

## Key Design Decisions to Make Early

1. **Domain scope**: start domain-specific (e.g. coding assistant) not general-purpose
   - Domain-specific → fixed ~50-node ontology → 95%+ extraction consistency → reliable transitions
   - General-purpose → open extraction → harder, more data needed to stabilize

2. **Session boundary**: 30 minutes is a reasonable default but tune**Resolution threshold**: start at 0.85, tune based on observed node explosion vs merge rate

4. **Top-k prediction**: prefetch context for top 2-3 predicted next states, not all of them

5. **Transition edge decay**: implement time-decay on old transitions (user workflows change)
   ```python
   effective_count = count * exp(-lambda * days_since_last_observation)
   ```

---

## Biggest Technical Risks

| Risk | Mitigation |
|---|---|
| Entity extraction inconsistency | Fixed domain ontology for v1; open extraction for v2 |
| Cold start | Blended personal + global prior |
| Node explosion | Aggressive entity resolution + resolution threshold tuning |
| Context window expansion making this less relevant | Focus on multi-agent use case where anticipation = throughput |
| Wrong predictions poisoning context | Confidence threshold — only prefetch if p > 0.4 |

---

## Highest Value Use Case (Build This First)

**Multi-agent pipelines**, not single-user chatbots.

In a multi-agent pipeline, each agent handoff requires a retrieval cycle. 10 agents × 3 retrieval cycles = 30 blocking latency hits. Anticipatory memory eliminates blocking retrieval by prefetching during upstream agent execution. This is a throughput multiplier, not just a UX improvement — and no current memory paper is specifically targeting this.

**Recommended v1 scope**: coding assistant with domain-specific ontology (~50 node types), single user, session-based transition learning, Neo4j + Graphackend, transition edge layer on top.

---

## References / Prior Work to Read

- **Graphiti repo**: https://github.com/getzep/graphiti (Apache 2.0 — your base layer)
- **Zep paper**: "Zep: A Temporal Knowledge Graph Architecture for Agent Memory"
- **Mem0 paper**: https://arxiv.org/html/2504.19413v1
- **Microsoft GraphRAG**: entity-centric KG construction, community summaries
- **MemGPT**: hierarchical memory, different approach but useful contrast

---

## What to Tell Claude Code to Bld First

```
1. Set up Neo4j locally
2. Install and configure Graphiti
3. Build a thin extraction wrapper:
   - Input: raw message
   - Output: primary node (current Markov state) + secondary nodes
   - Use a fixed ontology of ~50 node types for a coding assistant domain
4. Build transition edge writer:
   - Input: completed session node sequence
   - Output: incremented counts + renormalized probabilities on Neo4j edges
   
5. Build forward simulation function:
   - Input: current node
   - Output: top-3 next nodes by transition probability (blended personal + global)
6. Build prefetch function:
   - Input: list of predicted next nodes
   - Output: semantic context retrieved via Graphiti for those nodes
7. Wire everything into a single memory.update(message) and memory.prefetch() API
```

That's the complete v1 scope. Everything else is optimization.

