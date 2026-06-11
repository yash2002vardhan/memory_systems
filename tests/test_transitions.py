import math

from kgmm.graph import GLOBAL, GraphStore
from kgmm.transitions import TransitionModel, dedup_consecutive

NOW = 1_750_000_000.0
DAY = 86_400.0


def test_dedup_consecutive():
    assert dedup_consecutive(["a", "a", "b", "b", "b", "c"]) == ["a", "b", "c"]
    assert dedup_consecutive(["a", "b", "a"]) == ["a", "b", "a"]
    assert dedup_consecutive([]) == []


def test_counts_become_probabilities():
    store = GraphStore()
    model = TransitionModel(store)
    # django_models -> migration_conflict twice, -> api_endpoints once
    model.process_session("u1", ["django_models", "migration_conflict"], now=NOW)
    model.process_session("u1", ["django_models", "migration_conflict"], now=NOW)
    model.process_session("u1", ["django_models", "api_endpoints"], now=NOW)
    probs = model.probabilities("u1", "django_models", now=NOW)
    assert math.isclose(probs["migration_conflict"], 2 / 3)
    assert math.isclose(probs["api_endpoints"], 1 / 3)


def test_blending_cold_start_uses_global_prior():
    store = GraphStore()
    model = TransitionModel(store)
    # Another user trained the global prior.
    for _ in range(5):
        model.process_session("veteran", ["a", "b"], now=NOW)
    # Fresh user with zero sessions: pure global.
    probs = model.probabilities("newbie", "a", now=NOW)
    assert math.isclose(probs["b"], 1.0)


def test_blending_converges_to_personal():
    store = GraphStore()
    model = TransitionModel(store, personal_full_weight_sessions=20)
    # Global prior says a->b; personal history says a->c.
    model.process_session("other", ["a", "b"], now=NOW)
    for _ in range(20):
        model.process_session("me", ["a", "c"], now=NOW)
    probs = model.probabilities("me", "a", now=NOW)
    # 21 personal-ish sessions -> lambda = 1.0, but "me"'s own a->c also fed
    # the global prior, so check personal dominates.
    assert probs["c"] > 0.9


def test_time_decay_reduces_effective_count():
    store = GraphStore(decay_per_day=0.1)
    store.record_transition(GLOBAL, "a", "b", now=NOW)
    fresh = store.transition_counts(GLOBAL, "a", now=NOW)["b"]
    stale = store.transition_counts(GLOBAL, "a", now=NOW + 30 * DAY)["b"]
    assert math.isclose(fresh, 1.0)
    assert math.isclose(stale, math.exp(-0.1 * 30))


def test_unknown_source_returns_empty():
    model = TransitionModel(GraphStore())
    assert model.probabilities("u1", "never_seen", now=NOW) == {}
