"""Forward simulation: walk transition edges from the current state.

Given the current Markov state, return the top-k most likely next states.
``depth=2`` additionally explores continuations of each first-hop state,
scoring paths by the product of transition probabilities — useful when an
agent pipeline is about to take several steps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from kgmm.transitions import TransitionModel


@dataclass(frozen=True)
class Prediction:
    node: str
    probability: float
    path: tuple[str, ...]  # from current state to predicted node, exclusive of start


class ForwardSimulator:
    def __init__(self, model: TransitionModel):
        self.model = model

    def predict(
        self,
        user_id: str,
        current: str,
        k: int = 3,
        min_probability: float = 0.0,
        depth: int = 1,
        now: float | None = None,
    ) -> list[Prediction]:
        frontier = [Prediction(current, 1.0, ())]
        best: dict[str, Prediction] = {}
        for _ in range(depth):
            next_frontier: list[Prediction] = []
            for pred in frontier:
                for target, p in self.model.probabilities(user_id, pred.node, now=now).items():
                    path_p = pred.probability * p
                    if path_p < min_probability or target == current:
                        continue
                    candidate = Prediction(target, path_p, pred.path + (target,))
                    existing = best.get(target)
                    if existing is None or candidate.probability > existing.probability:
                        best[target] = candidate
                    next_frontier.append(candidate)
            frontier = next_frontier
        ranked = sorted(best.values(), key=lambda p: -p.probability)
        return ranked[:k]

    def predict_adaptive(
        self,
        user_id: str,
        current: str,
        max_k: int = 3,
        coverage: float = 0.8,
        min_probability: float = 0.05,
        now: float | None = None,
    ) -> list[Prediction]:
        """v4 adaptive prefetch breadth: return the smallest set of next
        states whose cumulative probability reaches `coverage`, capped at
        max_k. Confident chains prefetch 1 bundle; diffuse ones up to max_k;
        hopeless ones none. Cuts speculative waste without hurting hit rate.
        """
        ranked = self.predict(user_id, current, k=max_k,
                              min_probability=min_probability, now=now)
        kept, mass = [], 0.0
        for prediction in ranked:
            kept.append(prediction)
            mass += prediction.probability
            if mass >= coverage:
                break
        return kept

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

        Where the coverage rule STOPS adding bundles once kept mass reaches
        0.8 (sometimes skipping the bundle that would have hit), this goes
        WIDER exactly when the prediction is uncertain. The offline sweep
        (eval/v4/breadth_sweep.py, thresholds .45/.80) measured hit rate
        86->91.3% (SWE) and 90->92.7% (OH) vs coverage=0.8, for ~+5pt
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
