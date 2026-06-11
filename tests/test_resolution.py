from kgmm.resolution import EntityRegistry, string_similarity


def test_exact_match_passthrough():
    reg = EntityRegistry(seed_names=["migration_conflict"])
    assert reg.normalize("migration_conflict") == "migration_conflict"
    assert len(reg) == 1


def test_near_duplicate_merges():
    reg = EntityRegistry(threshold=0.8, seed_names=["migration_conflict"])
    assert reg.normalize("migration_conflicts") == "migration_conflict"
    assert len(reg) == 1


def test_distinct_entity_registers_new_node():
    reg = EntityRegistry(threshold=0.8, seed_names=["migration_conflict"])
    assert reg.normalize("redis_connection") == "redis_connection"
    assert len(reg) == 2


def test_embedding_path():
    fake_embeddings = {
        "migration_conflict": [1.0, 0.0],
        "migrations_failing": [0.95, 0.05],
        "redis_connection": [0.0, 1.0],
    }
    reg = EntityRegistry(
        threshold=0.85,
        embedder=lambda name: fake_embeddings[name],
        seed_names=["migration_conflict"],
    )
    assert reg.normalize("migrations_failing") == "migration_conflict"
    assert reg.normalize("redis_connection") == "redis_connection"


def test_string_similarity_bounds():
    assert string_similarity("abc", "abc") == 1.0
    assert string_similarity("migration conflict", "redis") < 0.5
