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

EXTRACT_PROMPT = """Extract durable, long-term facts about the user from this chat session — the kind of
stable information that would still be true and useful weeks or months from now.

INCLUDE:
- Stated preferences (likes, dislikes, communication style, formatting preferences)
- Stable attributes (profession, location, skills, languages, ongoing projects, relationships, pets)
- Decisions or commitments the user made (e.g. "decided to switch careers," "quit smoking")
- Long-running goals, constraints, or context (e.g. "training for a marathon in May," "managing a team of 5")
- Recurring patterns explicitly stated by the user (e.g. "I always review PRs on Fridays")

EXCLUDE:
- One-off task details, transient requests, or anything specific to this single session's task
- Small talk, pleasantries, or emotional reactions tied to a single moment
- Anything Claude/the assistant said — only extract facts about the user or their world
- Speculation or inference beyond what the user explicitly stated or clearly implied
- Sensitive attributes (health conditions, mental health, sexual orientation, religion, immigration status,
  legal issues) UNLESS the user is clearly stating them as a stable, ongoing fact relevant to future help
  (e.g. "I'm a type 1 diabetic" is fine to keep; a single vented frustration about a doctor's visit is not)

HANDLING UPDATES:
- If a fact appears to update or contradict an earlier one in the same session (e.g. moved cities, changed jobs),
  extract only the current/latest state, not the outdated one.

GRANULARITY:
- Each fact should be a single, atomic, self-contained statement (don't bundle multiple facts into one entry)
- Prefer fewer, higher-confidence facts over many speculative ones
- If nothing durable is present, return an empty list — do not invent facts to fill space

SCHEMA:
- "subject": a short, stable, lowercase snake_case key suitable for deduplication across sessions
  (e.g. "occupation", "home_location", "dietary_preference") — reuse common keys rather than inventing
  near-duplicates
- "statement": the fact itself, written as a clear, third-person, standalone sentence (e.g. "User works as
  a backend engineer at a fintech startup")

Session:
{session}

Return ONLY valid JSON in this exact format, with no preamble or commentary:
{{"facts": [{{"subject": "<key>", "statement": "<fact>"}}]}}
If no durable facts are present, return: {{"facts": []}}"""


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
        """Add extracted facts to the store (serial; preserves update-resolution order)."""
        added = 0
        for f in facts:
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
