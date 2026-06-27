"""Semantic memory via consolidation — the 'neocortical' system.

Sessions are consolidated into atomic, durable facts (LLM extraction). A new fact
about the same subject SUPERSEDES the older one (update-resolution), so the live
store always holds the current state of the world — exactly what knowledge-update
questions need. Retrieval is dense over the live (non-superseded) facts.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from biomem import llm

EXTRACT_PROMPT = """Extract durable, long-term facts about the user/world from this
chat session — preferences, attributes, decisions, and states worth remembering for
future sessions. Ignore small talk and one-off task minutiae.

Session:
{session}

Return ONLY JSON: {{"facts": [{{"subject": "<short stable key>", "statement": "<the fact>"}}]}}"""


@dataclass
class Fact:
    subject: str
    statement: str
    ts: float | None = None
    session_id: object = None
    superseded_by: int | None = None   # index of the newer fact, if any
    vec: list = field(default_factory=list)


class SemanticStore:
    def __init__(self, embedder, model: str = "gpt-4o-mini"):
        self.embedder = embedder
        self.model = model
        self.facts: list[Fact] = []

    def _extract(self, session_text: str) -> list:
        """LLM fact extraction only (no mutation) — safe to call in parallel threads."""
        try:
            return llm.chat_json(EXTRACT_PROMPT.format(session=session_text[:6000])).get("facts", []) or []
        except Exception as e:
            print(f"  extract failed: {e}")
            return []

    def _ingest_facts(self, facts: list, ts, session_id) -> int:
        """Add extracted facts to the store (serial; preserves update-resolution order).
        Robust to the LLM returning a fact as a bare string or other non-dict shapes."""
        added = 0
        for f in facts:
            if isinstance(f, str):
                f = {"statement": f}          # bare-string fact -> no subject key
            elif not isinstance(f, dict):
                continue                       # skip anything else (list/None/etc.)
            stmt = str(f.get("statement", "")).strip()
            if not stmt:
                continue
            self._add(str(f.get("subject", "")).strip(), stmt, ts, session_id)
            added += 1
        return added

    def consolidate(self, session_text: str, ts=None, session_id=None) -> int:
        """LLM-extract facts from a session and merge them with update-resolution."""
        return self._ingest_facts(self._extract(session_text), ts, session_id)

    def consolidate_batch(self, items: list, max_workers: int = 8) -> int:
        """Parallelize the slow LLM extraction across sessions (independent, I/O-bound),
        then add facts SERIALLY in order so supersede/update-resolution stays correct.
        items = list of (session_text, ts, session_id)."""
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            extracted = list(ex.map(self._extract, [it[0] for it in items]))
        return sum(self._ingest_facts(facts, ts, sid)
                   for (_txt, ts, sid), facts in zip(items, extracted))

    def _add(self, subject: str, statement: str, ts, session_id) -> None:
        # fast EXACT-key update-resolution (hippocampal encode): a newer fact about
        # the same subject supersedes the older one.
        vec = self.embedder(f"{subject}: {statement}")
        idx = len(self.facts)
        for old in self.facts:
            if (old.superseded_by is None and subject and old.subject
                    and subject.lower() == old.subject.lower()):
                old.superseded_by = idx   # newer fact about the same key wins
        self.facts.append(Fact(subject, statement, ts, session_id, None, vec))

    def live_facts(self) -> list[Fact]:
        return [f for f in self.facts if f.superseded_by is None]

    def retrieve(self, query: str, k: int = 5) -> list[Fact]:
        live = self.live_facts()
        if not live:
            return []
        q = np.asarray(self.embedder(query), dtype=np.float32)
        V = np.asarray([f.vec for f in live], dtype=np.float32)
        sim = V @ q / (np.linalg.norm(V, axis=1) * np.linalg.norm(q) + 1e-9)
        top = np.argsort(-sim)[:k]
        return [live[i] for i in top]

    @staticmethod
    def render(facts: list[Fact]) -> list[str]:
        out = []
        for f in facts:
            stamp = f"[{f.ts}] " if f.ts else ""
            body = f"{f.subject}: {f.statement}" if f.subject else f.statement
            out.append(stamp + body)
        return out
