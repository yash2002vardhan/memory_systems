"""MemorySystem — a biologically-inspired declarative memory layer (the facade).

Two parallel declarative systems (Squire 2004): EPISODIC events and SEMANTIC
consolidated facts. `ingest` writes each turn to episodic and consolidates the
session into semantic facts; `answer` arbitrates a pull from episodic + semantic
into an LLM reader.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biomem import llm, retrieval
from biomem.episodic import EpisodicStore
from biomem.semantic import SemanticStore


def _session_text(session) -> str:
    if isinstance(session, str):
        return session
    return "\n".join(f"{t.get('role', '')}: {t.get('content', '')}" for t in session)


def _stamp_key(rendered: str) -> str:
    """Sort key from a '[timestamp] body' string (undated sorts first)."""
    return rendered[1:rendered.index("]")] if rendered.startswith("[") and "]" in rendered else ""


def _reader(question: str, context: str, question_date=None) -> str:
    when = f" Today's date is {question_date}." if question_date else ""
    system = ("Answer the question using ONLY the provided memory. Be concise and direct. "
              "Facts are listed chronologically with [dates]; if two facts conflict, or the "
              "question asks about a current/latest state, prefer the MOST RECENT fact. Use the "
              "dates to reason about timing and order." + when +
              " If the memory does not contain the answer, say you don't know.")
    return llm.chat(system, f"Memory:\n{context}\n\nQuestion: {question}")


class MemorySystem:
    def __init__(self, embedder=None):
        self.embedder = embedder or llm.make_embedder()
        self.episodic = EpisodicStore(self.embedder)
        self.semantic = SemanticStore(self.embedder)
        # working-memory window size (sessions kept verbatim); 0 = off (the default —
        # the n=70 ablation showed it neutral-to-harmful; reranker is the kept lever).
        # Set BIOMEM_WINDOW>0 to re-enable.
        self.window_sessions = int(os.environ.get("BIOMEM_WINDOW", "0"))
        self.use_reranker = os.environ.get("BIOMEM_RERANK", "1") != "0"

    def ingest(self, sessions, dates=None, user_id: str = "user", consolidate: bool = True) -> None:
        """sessions: list of either raw strings or lists of {role, content} turns.
        consolidate=False gives a flat episodic-only store (the RAG baseline)."""
        pending = []
        for i, session in enumerate(sessions):
            ts = dates[i] if dates and i < len(dates) else None
            text = _session_text(session)
            if isinstance(session, str):
                self.episodic.add_event(session, ts, {"date": ts, "session": i})
            else:
                for t in session:
                    self.episodic.add_event(t.get("content", ""), ts,
                                            {"date": ts, "role": t.get("role"), "session": i})
            if consolidate:
                pending.append((text, ts, i))
        # parallelize the slow LLM consolidation across this instance's sessions
        if consolidate and pending:
            self.semantic.consolidate_batch(pending)

    def answer(self, question: str, question_date=None, k: int = 6, use_facts: bool = True) -> str:
        if not use_facts:
            # flat-RAG baseline: episodic dense+BM25 only (no consolidation/window/rerank)
            events = EpisodicStore.render(self.episodic.retrieve(question, k=k))
            ctx = "Relevant past messages:\n" + "\n".join(f"- {x}" for x in events) if events else ""
            return _reader(question, ctx or "(no memory)", question_date)

        # biomem: reranked hybrid retrieval over the fact ledger + episodic events,
        # plus a recent verbatim working-memory window.
        reranker = llm.make_reranker() if self.use_reranker else None
        retrieved = retrieval.search(question, self.semantic, self.episodic,
                                     self.embedder, reranker, k=k)
        retrieved = sorted(retrieved, key=_stamp_key)   # chronological for the A4 reader
        window = EpisodicStore.render(self.episodic.recent(self.window_sessions)) \
            if self.window_sessions > 0 else []
        shown = set(retrieved)
        window = [w for w in window if w not in shown]   # de-dup against retrieved
        ctx = ""
        if retrieved:
            ctx += ("Relevant memory (chronological; prefer the most recent if they conflict):\n"
                    + "\n".join(f"- {x}" for x in retrieved) + "\n\n")
        if window:
            ctx += "Most recent conversation:\n" + "\n".join(f"- {x}" for x in window)
        return _reader(question, ctx or "(no memory)", question_date)
