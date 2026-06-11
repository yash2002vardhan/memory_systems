from kgmm.extraction import RuleBasedExtractor


def test_alias_matching():
    ex = RuleBasedExtractor()
    result = ex.extract("after running makemigrations I get a migration conflict")
    names = {e.name for e in result.entities}
    assert "django_migrations" in names
    assert "migration_conflict" in names


def test_primary_prefers_problem_over_technology():
    ex = RuleBasedExtractor()
    result = ex.extract("celery worker is hitting connection refused against redis")
    assert result.primary.name == "connection_refused"


def test_symbolic_aliases_match():
    ex = RuleBasedExtractor()
    result = ex.extract("fixed it with migrate --fake")
    assert "fake_flag" in {e.name for e in result.entities}
    result = ex.extract("there's an n+1 in the serializer")
    assert "n_plus_one_query" in {e.name for e in result.entities}


def test_no_match_yields_empty():
    ex = RuleBasedExtractor()
    result = ex.extract("hello there, how are you today?")
    assert result.entities == []
    assert result.primary is None


def test_problem_resolution_edge_inferred():
    ex = RuleBasedExtractor()
    result = ex.extract("resolved the migration conflict with the fake flag")
    rels = {(r.source, r.type, r.target) for r in result.relationships}
    assert ("migration_conflict", "resolved_by", "fake_flag") in rels
