"""Transition edge writer + blended probability model.

Probabilities emerge from counting session sequences. No model training.

Cold start is handled by blending the user's personal transition
distribution with a global prior aggregated across all users:

    lambda = min(1, user_session_count / 20)
    p      = lambda * p_personal + (1 - lambda) * p_global
"""

from __future__ import annotations

from kgmm.graph import GLOBAL, GraphStore


def dedup_consecutive(sequence: list[str]) -> list[str]:
    """[A, A, B, B, B, C] -> [A, B, C]"""
    out: list[str] = []
    for item in sequence:
        if not out or out[-1] != item:
            out.append(item)
    return out


class TransitionModel:
    def __init__(self, store: GraphStore, personal_full_weight_sessions: int = 20):
        self.store = store
        self.personal_full_weight_sessions = personal_full_weight_sessions

    def process_session(
        self, user_id: str, node_sequence: list[str], now: float | None = None
    ) -> int:
        """Write a completed session's transitions. Returns transitions recorded."""
        sequence = dedup_consecutive(node_sequence)
        for source, target in zip(sequence, sequence[1:]):
            self.store.record_transition(user_id, source, target, now=now)
            self.store.record_transition(GLOBAL, source, target, now=now)
        self.store.increment_session_count(user_id)
        return max(0, len(sequence) - 1)

    def _distribution(self, scope: str, source: str, now: float | None) -> dict[str, float]:
        counts = self.store.transition_counts(scope, source, now=now)
        total = sum(counts.values())
        if total <= 0:
            return {}
        return {target: count / total for target, count in counts.items()}

    def probabilities(
        self, user_id: str, source: str, now: float | None = None
    ) -> dict[str, float]:
        """Blended next-state distribution from a source node."""
        sessions = self.store.session_counts.get(user_id, 0)
        lambda_w = min(1.0, sessions / self.personal_full_weight_sessions)
        p_personal = self._distribution(user_id, source, now)
        p_global = self._distribution(GLOBAL, source, now)

        targets = set(p_personal) | set(p_global)
        blended = {
            t: lambda_w * p_personal.get(t, 0.0) + (1 - lambda_w) * p_global.get(t, 0.0)
            for t in targets
        }
        # If one side is empty the blend sums to lambda or (1-lambda); renormalize.
        total = sum(blended.values())
        if total <= 0:
            return {}
        return {t: p / total for t, p in blended.items()}
