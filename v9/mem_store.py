"""In-memory transition store for the prefetch system.

No Neo4j, no Graphiti: the prefetch layer only needs to persist decayed
state->state transition counts. Exposes exactly the surface TransitionModel uses:
record_transition / transition_counts / increment_session_count / session_counts.
"""

from __future__ import annotations

import math

SECONDS_PER_DAY = 86_400.0


class MemStore:
    def __init__(self, decay_per_day: float = 0.01):
        self.decay = decay_per_day
        self.session_counts: dict[str, int] = {}
        self._t: dict[str, dict[str, dict[str, tuple[float, float]]]] = {} #dict[scope][src][dst] = (count, last_seen_timestamp)

    def record_transition(self, scope: str, src: str, dst: str, now: float) -> None:
        d = self._t.setdefault(scope, {}).setdefault(src, {})
        c, ls = d.get(dst, (0.0, now))
        d[dst] = (c * math.exp(-self.decay * (now - ls) / SECONDS_PER_DAY) + 1.0, now)

    def transition_counts(self, scope: str, src: str, now: float) -> dict[str, float]:
        d = self._t.get(scope, {}).get(src, {})
        return {dst: c * math.exp(-self.decay * (now - ls) / SECONDS_PER_DAY)
                for dst, (c, ls) in d.items()}

    def increment_session_count(self, scope: str) -> None:
        self.session_counts[scope] = self.session_counts.get(scope, 0) + 1
