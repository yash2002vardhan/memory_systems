# ============================================================================
# COMMENTED OUT -- NOT PART OF THE TESTED V3 SYSTEM
# Tests for the v1 Memory facade (kgmm/memory.py), which is itself
# commented out.
# Kept for reference; uncomment to restore.
# ============================================================================

# from kgmm import Memory
#
# NOW = 1_750_000_000.0
# MIN = 60.0
#
#
# def train_workflow(memory: Memory, user: str, repeats: int = 5) -> float:
#     """Teach: django_models -> migration_conflict -> fake_flag."""
#     clock = NOW
#     for _ in range(repeats):
#         memory.update("working on django models", user_id=user, now=clock)
#         memory.update("hit a migration conflict", user_id=user, now=clock + MIN)
#         memory.update(
#             "fixed the migration conflict with migrate --fake",
#             user_id=user,
#             now=clock + 2 * MIN,
#         )
#         memory.end_session(user_id=user, now=clock + 2 * MIN)
#         clock += 100 * MIN
#     return clock
#
#
# def test_prediction_after_training():
#     memory = Memory()
#     clock = train_workflow(memory, "dev")
#     result = memory.update("back to the django models", user_id="dev", now=clock)
#     assert result.primary == "django_models"
#     assert result.predictions
#     assert result.predictions[0].node == "migration_conflict"
#     assert "migration_conflict" in result.prefetched
#
#
# def test_prefetch_hit_on_correct_prediction():
#     memory = Memory()
#     clock = train_workflow(memory, "dev")
#     memory.update("editing the django models again", user_id="dev", now=clock)
#     result = memory.update("ugh, migration conflict again", user_id="dev", now=clock + MIN)
#     assert result.context_was_prefetched
#     assert result.context.node == "migration_conflict"
#     # The prefetched bundle carries the learned resolution as semantic context.
#     assert any("fake_flag" in fact for fact in result.context.facts)
#
#
# def test_first_message_is_cold():
#     memory = Memory()
#     clock = train_workflow(memory, "dev")
#     result = memory.update("working on django models", user_id="dev", now=clock)
#     assert not result.context_was_prefetched
#
#
# def test_cold_start_from_global_prior():
#     memory = Memory()
#     clock = train_workflow(memory, "veteran")
#     # Brand-new user benefits from the veteran's transitions.
#     result = memory.update("touching the django models", user_id="rookie", now=clock)
#     assert result.predictions and result.predictions[0].node == "migration_conflict"
#
#
# def test_session_gap_splits_sessions():
#     memory = Memory(session_gap_minutes=30)
#     memory.update("working on django models", user_id="dev", now=NOW)
#     # 2 hours later: previous session auto-closes (single node -> no transitions),
#     # and a fresh session starts.
#     memory.update("hit a migration conflict", user_id="dev", now=NOW + 120 * MIN)
#     assert memory.transitions.probabilities("dev", "django_models", now=NOW + 120 * MIN) == {}
#
#
# def test_end_session_writes_transitions():
#     memory = Memory()
#     memory.update("working on django models", user_id="dev", now=NOW)
#     memory.update("hit a migration conflict", user_id="dev", now=NOW + MIN)
#     recorded = memory.end_session(user_id="dev", now=NOW + MIN)
#     assert recorded == 1
#     probs = memory.transitions.probabilities("dev", "django_models", now=NOW + MIN)
#     assert probs["migration_conflict"] == 1.0
#
#
# def test_store_roundtrip(tmp_path):
#     memory = Memory()
#     train_workflow(memory, "dev")
#     path = tmp_path / "graph.json"
#     memory.store.save(str(path))
#     from kgmm.graph import GraphStore
#
#     restored = GraphStore.load(str(path))
#     rebuilt = Memory(store=restored)
#     result = rebuilt.update("django models work", user_id="dev", now=NOW + 10_000)
#     assert result.predictions[0].node == "migration_conflict"
