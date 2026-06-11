"""Forward simulation: walk transition edges from the current state.

Given the current Markov state, return the top-k most likely next states.
``depth=2`` additionally explores continuations of each first-hop state,
scoring paths by the product of transition probabilities — useful when an
agent pipeline is about to take several steps.
"""

from __future__ import annotations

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
