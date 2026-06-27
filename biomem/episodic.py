"""Episodic memory — the 'hippocampal' system.

One-shot, contextual, time-stamped: each turn/event is stored verbatim with its
timestamp and an embedding. Retrieval blends dense similarity with BM25 lexical
overlap (hybrid), which is the recall workhorse for specific past events.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from v9.repo_store import _BM25, _tokens  # reuse the lexical retriever


@dataclass
class Event:
    text: str #raw text
    ts: float | None = None #timestamp
    meta: dict = field(default_factory=dict) #metadata


class EpisodicStore:
    """Append-only event store with hybrid (dense + BM25) retrieval."""

    def __init__(self, embedder, alpha: float = 0.5):
        self.embedder = embedder
        self.alpha = alpha  # weight on dense vs. lexical
        self.events: list[Event] = []
        self._vecs: list[list[float]] = []
        self._bm25: _BM25 | None = None

    def add_event(self, text: str, ts=None, meta=None) -> None:
        if not text or not text.strip():
            return
        self.events.append(Event(text, ts, meta or {}))
        self._vecs.append(self.embedder(text))
        self._bm25 = None  # invalidate lexical index

    def _ensure_bm25(self) -> None:
        if self._bm25 is None:
            self._bm25 = _BM25([_tokens(e.text) for e in self.events])

    @staticmethod
    def _norm(x: np.ndarray) -> np.ndarray:
        lo, hi = float(x.min()), float(x.max())
        return (x - lo) / (hi - lo + 1e-9)

    def recent(self, n_sessions: int = 3) -> list[Event]:
        """Working-memory window: verbatim events from the most recent `n_sessions`
        (by meta['session'] index), in original order. Falls back to the last
        `n_sessions` events if no session ids are present."""
        if not self.events:
            return []
        seen = [s for s in dict.fromkeys(e.meta.get("session") for e in self.events)
                if s is not None]
        if not seen:
            return self.events[-n_sessions:]
        keep = set(seen[-n_sessions:])
        return [e for e in self.events if e.meta.get("session") in keep]

    def retrieve(self, query: str, k: int = 5) -> list[Event]:
        if not self.events:
            return []
        q = np.asarray(self.embedder(query), dtype=np.float32)
        V = np.asarray(self._vecs, dtype=np.float32)
        dense = V @ q / (np.linalg.norm(V, axis=1) * np.linalg.norm(q) + 1e-9)
        self._ensure_bm25()
        lex = np.asarray(self._bm25.scores(_tokens(query)))
        score = self.alpha * self._norm(dense) + (1 - self.alpha) * self._norm(lex)
        top = np.argsort(-score)[:k]
        return [self.events[i] for i in top]

    @staticmethod
    def render(events: list[Event]) -> list[str]:
        out = []
        for e in events:
            stamp = e.meta.get("date") or e.ts
            out.append(f"[{stamp}] {e.text}" if stamp else e.text)
        return out
