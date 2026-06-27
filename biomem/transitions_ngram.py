"""N-gram next-state predictor for the prefetch lever (Track 2).

order=1 is the plain Markov model already used (cur -> next). order=2 keys transitions
on the PAIR (prev, cur) -> next, which captures context-dependent tool sequences, and
backs off to the 1st-order table whenever a pair was never seen in training — so a
2nd-order model is never worse than 1st-order, only more specific when it has evidence.

Self-loops are kept (a repeated tool is a real, predictable transition).
"""

from __future__ import annotations

from collections import defaultdict


class NGramPredictor:
    def __init__(self, order: int = 2):
        self.order = order
        self._t1: dict = defaultdict(lambda: defaultdict(int))          # cur -> next
        self._t2: dict = defaultdict(lambda: defaultdict(int))          # (prev,cur) -> next

    def fit(self, chains: list[list[str]]) -> "NGramPredictor":
        for seq in chains:
            for a, b in zip(seq, seq[1:]):
                self._t1[a][b] += 1
            if self.order >= 2:
                for a, b, c in zip(seq, seq[1:], seq[2:]):
                    self._t2[(a, b)][c] += 1
        return self

    @staticmethod
    def _topk(counts: dict, k: int) -> list[str]:
        return [x for x, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:k]]

    def predict(self, prev, cur, k: int = 3) -> list[str]:
        """Top-k next states. Uses the (prev,cur) distribution when available,
        otherwise backs off to the 1st-order cur distribution."""
        if self.order >= 2 and prev is not None:
            pair = self._t2.get((prev, cur))
            if pair:
                return self._topk(pair, k)
        return self._topk(self._t1.get(cur, {}), k)

    def predict_prefix(self, prefix: list[str], k: int = 3) -> list[str]:
        """Uniform interface with GRUPredictor: the n-gram uses only the last 1-2
        states of the prefix (that's its order)."""
        if not prefix:
            return []
        prev = prefix[-2] if len(prefix) >= 2 else None
        return self.predict(prev, prefix[-1], k)
