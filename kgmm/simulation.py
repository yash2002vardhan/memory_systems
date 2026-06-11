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
