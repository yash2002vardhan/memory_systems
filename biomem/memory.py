"""MemorySystem — a biologically-inspired declarative memory layer (the facade).

Two parallel declarative systems (Squire 2004): EPISODIC events and SEMANTIC
consolidated facts. `ingest` writes each turn to episodic and consolidates the
session into semantic facts; `answer` arbitrates a pull from episodic + semantic
into an LLM reader.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biomem import llm
from biomem.episodic import EpisodicStore
from biomem.semantic import SemanticStore


def _session_text(session) -> str:
    if isinstance(session, str):
        return session
    return "\n".join(f"{t.get('role', '')}: {t.get('content', '')}" for t in session)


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
        fact_objs = self.semantic.retrieve(question, k=k) if use_facts else []
        fact_objs = sorted(fact_objs, key=lambda f: str(f.ts or ""))   # chronological → latest last
        facts = SemanticStore.render(fact_objs)
        events = EpisodicStore.render(self.episodic.retrieve(question, k=k))
        ctx = ""
        if facts:
            ctx += ("Known facts (chronological; prefer the most recent if they conflict):\n"
                    + "\n".join(f"- {x}" for x in facts) + "\n\n")
        if events:
            ctx += "Relevant past messages:\n" + "\n".join(f"- {x}" for x in events)
        return _reader(question, ctx or "(no memory)", question_date)
