import math

from kgmm.graph import GraphStore
from kgmm.simulation import ForwardSimulator
from kgmm.transitions import TransitionModel

NOW = 1_750_000_000.0


def build_simulator() -> ForwardSimulator:
    store = GraphStore()
    model = TransitionModel(store)
    # a -> b (x3), a -> c (x1); b -> d (x2)
    model.process_session("u", ["a", "b", "d"], now=NOW)
    model.process_session("u", ["a", "b", "d"], now=NOW)
    model.process_session("u", ["a", "b"], now=NOW)
    model.process_session("u", ["a", "c"], now=NOW)
    return ForwardSimulator(model)


def test_top_k_ordering():
    sim = build_simulator()
    preds = sim.predict("u", "a", k=2, now=NOW)
    assert [p.node for p in preds] == ["b", "c"]
    assert math.isclose(preds[0].probability, 0.75)


def test_min_probability_filters():
    sim = build_simulator()
    preds = sim.predict("u", "a", k=3, min_probability=0.4, now=NOW)
    assert [p.node for p in preds] == ["b"]


def test_depth_two_walks_paths():
    sim = build_simulator()
    preds = sim.predict("u", "a", k=5, depth=2, now=NOW)
    by_node = {p.node: p for p in preds}
    assert "d" in by_node  # reachable only via a -> b -> d
    assert by_node["d"].path == ("b", "d")
    # b -> d is b's only observed transition, so p(d|b) = 1.0
    assert math.isclose(by_node["d"].probability, 0.75 * 1.0)


def test_no_transitions_no_predictions():
    sim = build_simulator()
    assert sim.predict("u", "unseen_node", now=NOW) == []
