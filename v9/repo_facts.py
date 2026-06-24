"""BM25 repo-code content backend (fact_source) for the prefetch layer.

Given a predicted state + the issue, returns the most relevant code chunks from the
project itself, indexed at the instance's base commit. No embeddings. Plugs into
PrefetchCoordinator via the fact_source interface: set_context / __call__.
"""

from __future__ import annotations

from time import perf_counter


class BM25RepoFacts:
    def __init__(self, store, max_results: int = 5):
        self.store = store
        self.max_results = max_results
        self.repo = self.sha = self.issue = ""
        self.ready = False
        self.build_ms: list[float] = []
        self.stats = {"calls": 0, "empty": 0}

    def set_context(self, repo: str, sha: str, issue: str) -> None:
        self.repo, self.sha, self.issue = repo, sha, issue
        self.ready = self.store.build_lexical(repo, sha)

    def __call__(self, state: str) -> list[str]:
        self.stats["calls"] += 1
        if not self.ready:
            self.stats["empty"] += 1
            return []
        q = f"{state.replace('_', ' ')} — {self.issue[:250]}"
        t0 = perf_counter()
        chunks = self.store.retrieve_bm25(self.repo, self.sha, q, k=self.max_results)
        self.build_ms.append((perf_counter() - t0) * 1000)
        if not chunks:
            self.stats["empty"] += 1
        return chunks
