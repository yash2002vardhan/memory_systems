"""Fixed coding-assistant ontology — the Markov state space for v1.

A domain-specific, closed set of ~55 node types gives near-deterministic
extraction consistency, which is what makes transition probabilities
stabilize quickly (open extraction is the v2 problem).
"""

from dataclasses import dataclass

NodeType = str  # "technology" | "problem" | "resolution" | "concept"

# Primary-node selection priority: where the user *is* is best described by
# the problem they're in, then the fix being applied, then the tech involved.
# "activity" states come from observed tool usage (e.g. running tests), not
# message text, and rank last so they never override an explicit problem.
PRIMARY_PRIORITY: dict[NodeType, int] = {
    "problem": 0,
    "resolution": 1,
    "technology": 2,
    "concept": 3,
    "activity": 4,
}


@dataclass(frozen=True)
class OntologyNode:
    name: str
    type: NodeType
    aliases: tuple[str, ...] = ()


def _t(name: str, *aliases: str) -> OntologyNode:
    return OntologyNode(name, "technology", aliases)


def _p(name: str, *aliases: str) -> OntologyNode:
    return OntologyNode(name, "problem", aliases)


def _r(name: str, *aliases: str) -> OntologyNode:
    return OntologyNode(name, "resolution", aliases)


def _c(name: str, *aliases: str) -> OntologyNode:
    return OntologyNode(name, "concept", aliases)


def _a(name: str, *aliases: str) -> OntologyNode:
    return OntologyNode(name, "activity", aliases)


CODING_ONTOLOGY: tuple[OntologyNode, ...] = (
    # --- technologies -----------------------------------------------------
    _t("python"),
    _t("django"),
    _t("django_models", "django models", "models.py", "model class"),
    _t("django_migrations", "django migration", "django migrations", "makemigrations", "manage.py migrate"),
    _t("celery_tasks", "celery", "celery task", "celery worker"),
    _t("redis_connection", "redis"),
    _t("postgres", "postgresql", "psql"),
    _t("sqlite"),
    _t("docker", "dockerfile"),
    _t("docker_compose", "docker compose", "docker-compose"),
    _t("kubernetes", "k8s"),
    _t("react_components", "react", "react component", "jsx"),
    _t("typescript", "tsc"),
    _t("api_endpoints", "api endpoint", "rest api", "endpoint"),
    _t("graphql"),
    _t("pytest", "py.test"),
    _t("git", "git branch", "git rebase"),
    _t("github_actions", "github actions", "gh actions", "workflow yaml"),
    _t("nginx"),
    _t("websockets", "websocket"),
    # --- problems ----------------------------------------------------------
    _p("migration_conflict", "migration conflict", "conflicting migrations", "migrations conflict",
       "migration error", "migrations failing", "duplicate migration"),
    _p("import_error", "importerror", "import error", "modulenotfounderror", "module not found"),
    _p("circular_import", "circular import", "circular dependency"),
    _p("race_condition", "race condition", "data race"),
    _p("deadlock"),
    _p("memory_leak", "memory leak", "oom", "out of memory"),
    _p("n_plus_one_query", "n+1", "n plus one", "n+1 query", "n+1 queries"),
    _p("slow_query", "slow query", "query is slow", "query performance"),
    _p("auth_failure", "auth failure", "401", "unauthorized", "authentication failed", "login failing"),
    _p("token_expiry", "token expired", "expired token", "jwt expired"),
    _p("cors_error", "cors", "cross-origin"),
    _p("connection_refused", "connection refused", "econnrefused", "cannot connect"),
    _p("timeout_error", "timeout", "timed out", "request timeout"),
    _p("dependency_conflict", "dependency conflict", "version conflict", "incompatible versions",
       "resolution failed"),
    _p("flaky_test", "flaky test", "flaky tests", "intermittent failure", "test passes locally"),
    _p("merge_conflict", "merge conflict", "merge conflicts", "rebase conflict"),
    _p("type_error", "typeerror", "type error", "type mismatch"),
    _p("null_reference", "nonetype", "null reference", "undefined is not", "attributeerror"),
    # --- resolutions ---------------------------------------------------------
    _r("fake_flag", "--fake", "fake flag", "fake migration", "migrate --fake"),
    _r("squash_migrations", "squash migrations", "squashmigrations", "squash the migrations"),
    _r("retry_with_backoff", "retry with backoff", "exponential backoff", "add retries"),
    _r("connection_pooling", "connection pool", "connection pooling", "pgbouncer"),
    _r("eager_loading", "select_related", "prefetch_related", "eager load", "eager loading"),
    _r("add_index", "add an index", "add index", "create index", "db_index"),
    _r("cache_invalidation", "invalidate cache", "cache invalidation", "bust the cache"),
    _r("pin_dependency", "pin the version", "pin dependency", "pin version", "lock the version"),
    _r("mock_external_service", "mock the api", "mock external", "mock the service", "stub the service"),
    _r("increase_timeout", "increase timeout", "raise the timeout", "bump timeout"),
    _r("refresh_token_flow", "refresh token", "token refresh"),
    _r("rebase_branch", "rebase onto", "rebase the branch", "git pull --rebase"),
    # --- concepts ----------------------------------------------------------
    _c("testing", "unit test", "unit tests", "test suite", "integration test"),
    _c("debugging", "debug", "stack trace", "traceback"),
    _c("deployment", "deploy", "deploying", "release"),
    _c("refactoring", "refactor", "clean up the code"),
    _c("code_review", "code review", "review the pr", "pull request review"),
    _c("performance", "optimize", "optimization", "latency"),
    _c("security", "vulnerability", "cve"),
    _c("logging", "log output", "add logging", "log statement"),
    _c("error_handling", "error handling", "exception handling", "try/except"),
    _c("documentation", "docs", "docstring", "readme"),
    # --- expansion from real-transcript coverage analysis (June 2026) -------
    # technologies / domains observed in actual sessions
    _t("supabase"),
    _t("fastapi"),
    _t("nextjs", "next.js"),
    _t("streamlit"),
    _t("httpx"),
    _t("google_drive", "gdrive", "google drive", "drive folder", "drive upload"),
    _t("browser_automation", "playwright", "selenium", "puppeteer", "headless browser"),
    _t("jupyter_notebook", "notebook", "jupyter", "ipynb", "cell output", "notebook cell"),
    _t("instagram_pipeline", "instagram", "insta", "reels", "cdninstagram"),
    _t("youtube_data", "youtube", "channel", "channels", "watchlist", "subscriber"),
    _t("video_processing", "video", "videos", "shorts", "thumbnail", "thumbnails"),
    _t("image_assets", "image", "images", "png", "logo", "icon", "screenshot"),
    _t("ui_components", "component", "components", "card", "tab", "button", "modal",
       "navbar", "sidebar", "dropdown"),
    _t("page_layout", "page", "layout", "section", "header", "footer", "landing page"),
    _t("styling", "css", "tailwind", "style", "styles", "styling", "dark mode", "theme",
       "font", "color scheme"),
    _t("data_pipeline", "pipeline", "etl", "data fetcher", "fetcher", "scraper",
       "scraping", "crawler"),
    _t("ml_model", "ml model", "model accuracy", "classifier", "training", "dataset",
       "train the model", "kde plot"),
    _t("plotting", "plot", "plots", "chart", "graph", "matplotlib", "visualization"),
    # problems observed in real user messages
    _p("rate_limit", "rate limit", "rate-limit", "429", "too many requests"),
    _p("not_working", "not working", "doesn't work", "isn't working", "broken",
       "stopped working", "no longer works", "still failing"),
    _p("wrong_output", "wrong data", "incorrect", "wrong results", "wrong value",
       "unexpected output", "data mismatch"),
    _p("layout_issue", "overlapping", "misaligned", "alignment", "overflow", "cut off",
       "not visible", "squished"),
    _p("build_failure", "build failed", "build error", "compilation error", "won't compile"),
    _p("crash", "crashes", "crashed", "500 error", "internal server error"),
    # generic product-iteration intent
    _c("feature_work", "feature", "features", "feature request"),
    # activity states — derived from assistant tool calls, not message text
    _a("code_editing"),
    _a("code_exploration"),
    _a("test_execution"),
    _a("script_execution"),
    _a("dependency_install"),
    _a("git_operations"),
    _a("web_research"),
)

ONTOLOGY_BY_NAME: dict[str, OntologyNode] = {n.name: n for n in CODING_ONTOLOGY}
