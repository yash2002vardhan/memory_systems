"""Hybrid retrieval + cross-encoder rerank over the declarative stores.

Gathers candidates from BOTH the semantic fact ledger and the episodic event store,
each ranked by dense similarity AND BM25 lexical overlap, fuses the four rankings with
Reciprocal Rank Fusion (RRF), then reranks the fused shortlist with a local
cross-encoder (bge-reranker-base). Per-candidate granularity is preserved end-to-end —
no summary blob — so the reranker has fine-grained items to score.

Biology: dense+lexical recall = associative cue matching; the cross-encoder = focused
pattern completion that picks the trace that actually answers the cue.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from v9.repo_store import _BM25, _tokens

RRF_K = 60


@dataclass
class Candidate:
    body: str          # plain text used for BM25 + reranking
    display: str       # timestamped string handed to the reader
    vec: list          # embedding (for dense ranking)


def _gather(semantic, episodic) -> list[Candidate]:
    cands: list[Candidate] = []
    for f in semantic.live_facts():
        body = f"{f.subject}: {f.statement}" if f.subject else f.statement
        stamp = f"[{f.ts}] " if f.ts else ""
        cands.append(Candidate(body, stamp + body, f.vec))
    for e, v in zip(episodic.events, episodic._vecs):
        stamp = e.meta.get("date") or e.ts
        display = f"[{stamp}] {e.text}" if stamp else e.text
        cands.append(Candidate(e.text, display, v))
    return cands


def _rank_indices(scores: np.ndarray) -> list[int]:
    """Indices sorted best-first."""
    return list(np.argsort(-scores))


def _rrf(rankings: list[list[int]], n: int) -> list[int]:
    """Reciprocal Rank Fusion over several best-first index rankings."""
    fused = np.zeros(n)
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] += 1.0 / (RRF_K + rank)
    return _rank_indices(fused)


def search(query, semantic, episodic, embedder, reranker=None,
           k: int = 6, pool: int = 20) -> list[str]:
    """Return up to `k` reranked, timestamped candidate strings for the reader.

    Dense + BM25 over semantic facts and episodic events -> RRF -> cross-encoder rerank
    of the fused top-`pool`. Falls back to the RRF order if no reranker is supplied."""
    cands = _gather(semantic, episodic)
    if not cands:
        return []
    n = len(cands)

    q = np.asarray(embedder(query), dtype=np.float32)
    V = np.asarray([c.vec for c in cands], dtype=np.float32)
    dense = V @ q / (np.linalg.norm(V, axis=1) * np.linalg.norm(q) + 1e-9)

    bm25 = _BM25([_tokens(c.body) for c in cands])
    lex = np.asarray(bm25.scores(_tokens(query)))

    fused = _rrf([_rank_indices(dense), _rank_indices(lex)], n)
    shortlist = fused[:pool]

    if reranker is not None:
        docs = [cands[i].body for i in shortlist]
        order = np.argsort(-np.asarray(reranker(query, docs)))
        shortlist = [shortlist[i] for i in order]

    # de-dup by display text, preserve order, cap at k
    out, seen = [], set()
    for i in shortlist:
        d = cands[i].display
        if d not in seen:
            seen.add(d)
            out.append(d)
        if len(out) >= k:
            break
    return out
