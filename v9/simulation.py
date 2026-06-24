"""Forward simulation: from the current state, predict the next states.

This is where v8's one change lives. `predict` returns the top-k next states by
blended transition probability; `predict_entropy_adaptive` (v8) then decides HOW
MANY of them to actually prefetch, by the spread of the distribution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from v8.transitions import TransitionModel


@dataclass(frozen=True)
class Prediction:
    node: str
    probability: float


class ForwardSimulator:
    def __init__(self, model: TransitionModel):
        self.model = model

    def predict(
        self,
        user_id: str,
        current: str,
        k: int = 3,
        min_probability: float = 0.0,
        now: float | None = None,
    ) -> list[Prediction]:
        """Top-k next states by blended transition probability."""
        probs = self.model.probabilities(user_id, current, now=now)
        ranked = sorted(
            (Prediction(target, p) for target, p in probs.items()
             if target != current and p >= min_probability),
            key=lambda pr: -pr.probability,
        )
        return ranked[:k]

    def predict_entropy_adaptive(
        self,
        user_id: str,
        current: str,
        max_k: int = 3,
        peaked: float = 0.45,
        diffuse: float = 0.80,
        min_probability: float = 0.05,
        now: float | None = None,
    ) -> list[Prediction]:
        """v8 breadth: size the prefetch by the normalized Shannon entropy of
        the candidate distribution — 1 bundle when peaked (< `peaked`), 2 when
        moderate, max_k when near-flat (>= `diffuse`).

        Where the older cumulative-coverage rule STOPS adding bundles once kept
        mass reaches 0.8 (sometimes skipping the bundle that would have hit),
        this goes WIDER exactly when the prediction is uncertain. The offline
        sweep (breadth_sweep.py, thresholds .45/.80) measured hit rate
        86->91.3% (SWE) and 90->92.7% (OpenHands) vs coverage=0.8, for ~+5pt
        speculative waste — chosen because hit rate is the priority.
        """
        ranked = self.predict(user_id, current, k=max_k,
                              min_probability=min_probability, now=now)
        if len(ranked) <= 1:
            return ranked
        total = sum(p.probability for p in ranked)
        ps = [p.probability / total for p in ranked]
        h = -sum(x * math.log(x) for x in ps if x > 0) / math.log(len(ps))
        k = 1 if h < peaked else 2 if h < diffuse else max_k
        return ranked[:k]
