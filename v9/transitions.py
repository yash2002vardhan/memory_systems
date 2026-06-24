"""The Markov layer: transition probabilities emerge from counting.

No model training, no GPU. A session is a list of states; every adjacent pair
increments a transition edge in BOTH a per-dataset *personal* scope and a shared
*global* scope. Probabilities are normalized decayed counts, computed on read,
and blended personal+global for cold start:

    lambda = min(1, user_session_count / 20)     # personal weight
    p      = lambda * p_personal + (1 - lambda) * p_global

The store is the Neo4j-backed `UnifiedGraph` (unified_graph.py); this class only
touches its record_transition / transition_counts / session_counts surface.
"""

from __future__ import annotations


def dedup_consecutive(sequence: list[str]) -> list[str]:
    """[A, A, B, B, B, C] -> [A, B, C]. Persistence within one state carries no
    transition signal, so consecutive repeats are collapsed before learning."""
    out: list[str] = []
    for item in sequence:
        if not out or out[-1] != item:
            out.append(item)
    return out


class TransitionModel:
    def __init__(self, store, global_scope: str, personal_full_weight_sessions: int = 20):
        self.store = store
        self.global_scope = global_scope
        self.personal_full_weight_sessions = personal_full_weight_sessions

    def process_session(self, user_id: str, node_sequence: list[str],
                        now: float | None = None) -> int:
        """Write a completed session's transitions into the personal and global
        scopes. Returns the number of transitions recorded."""
        seq = dedup_consecutive(node_sequence)
        for src, dst in zip(seq, seq[1:]):
            self.store.record_transition(user_id, src, dst, now=now)
            self.store.record_transition(self.global_scope, src, dst, now=now)
        self.store.increment_session_count(user_id)
        return max(0, len(seq) - 1)

    def _distribution(self, scope: str, source: str, now: float | None) -> dict[str, float]:
        """Decayed transition counts out of `source` in `scope`, normalized to a
        probability distribution."""
        counts = self.store.transition_counts(scope, source, now=now)
        total = sum(counts.values())
        if total <= 0:
            return {}
        return {target: count / total for target, count in counts.items()}

    def probabilities(self, user_id: str, source: str,
                      now: float | None = None) -> dict[str, float]:
        """Blended next-state distribution: the user's personal history weighted
        by how much of it we've seen, the global prior filling the rest."""
        sessions = self.store.session_counts.get(user_id, 0)
        lam = min(1.0, sessions / self.personal_full_weight_sessions)
        p_u = self._distribution(user_id, source, now)
        p_g = self._distribution(self.global_scope, source, now)
        targets = set(p_u) | set(p_g)
        blended = {t: lam * p_u.get(t, 0) + (1 - lam) * p_g.get(t, 0) for t in targets}
        total = sum(blended.values())
        return {t: p / total for t, p in blended.items()} if total > 0 else {}
