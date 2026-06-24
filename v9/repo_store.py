"""Index a repo's source at a specific commit for BM25 retrieval.

Each repo is cloned once (blobless partial clone), the instance's base commit is
checked out, and the .py files are chunked. Retrieval is BM25 (lexical) over those
chunks — no embeddings. This is the content backend for the prefetch system: for
code, BM25 beat both dense embeddings and a KG memory in our evaluation.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

SRC_EXT = (".py",)
SKIP_DIRS = {".git", "node_modules", "vendor", "build", "dist", "__pycache__",
             ".tox", ".eggs", "docs", "doc", "examples", "benchmarks", "asv_bench",
             ".github", "ci", "scripts"}
CHUNK_LINES = 140
MAX_CHUNK_CHARS = 6000
DEFAULT_MAX_CHUNKS = 1200


def _git(*args) -> tuple[int, str]:
    r = subprocess.run(["git", *args], capture_output=True, text=True)
    return r.returncode, (r.stderr or r.stdout)


def clone_repo(url: str, dest: Path) -> bool:
    if (dest / ".git").exists():
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    code, msg = _git("clone", "--filter=blob:none", "--quiet", url, str(dest))
    if code != 0:
        print(f"  clone failed {url}: {msg.strip()[:160]}")
        return False
    return True


def checkout(dest: Path, sha: str) -> bool:
    code, _ = _git("-C", str(dest), "checkout", "-f", "--quiet", sha)
    if code == 0:
        return True
    _git("-C", str(dest), "fetch", "--quiet", "origin", sha)
    code, msg = _git("-C", str(dest), "checkout", "-f", "--quiet", sha)
    if code != 0:
        print(f"  checkout {sha} failed: {msg.strip()[:160]}")
        return False
    return True


def iter_chunks(root: Path, max_chunks: int):
    """Yield (relpath, chunk_text) for .py files, ~CHUNK_LINES per chunk, path-tagged."""
    n = 0
    for path in sorted(root.rglob("*.py")):
        if any(part in SKIP_DIRS for part in path.relative_to(root).parts):
            continue
        try:
            text = path.read_text(errors="ignore")
        except Exception:
            continue
        rel = path.relative_to(root).as_posix()
        lines = text.splitlines()
        for i in range(0, max(len(lines), 1), CHUNK_LINES):
            body = "\n".join(lines[i:i + CHUNK_LINES])[:MAX_CHUNK_CHARS]
            if not body.strip():
                continue
            yield rel, f"# {rel}\n{body}"
            n += 1
            if n >= max_chunks:
                return


_WORD = re.compile(r"[A-Za-z0-9_]+")


def _tokens(text: str) -> list[str]:
    """Lexical tokens for BM25: lowercased words + snake/camel identifier splits."""
    out = []
    for w in _WORD.findall(text.lower()):
        out.append(w)
        for p in re.split(r"_|(?<=[a-z])(?=[A-Z])", w):
            if p and p.lower() != w:
                out.append(p.lower())
    return out


class _BM25:
    """Compact BM25-Okapi over a fixed chunk corpus (no external deps)."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.N = len(docs)
        self.dl = [len(d) for d in docs]
        self.avgdl = sum(self.dl) / max(self.N, 1)
        self.tf = [Counter(d) for d in docs]
        self.postings: dict[str, list[int]] = {}
        for i, d in enumerate(docs):
            for t in set(d):
                self.postings.setdefault(t, []).append(i)
        self.idf = {t: math.log(1 + (self.N - len(p) + 0.5) / (len(p) + 0.5))
                    for t, p in self.postings.items()}

    def scores(self, q_tokens: list[str]) -> np.ndarray:
        s = np.zeros(self.N)
        for t in q_tokens:
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i in self.postings[t]:
                f = self.tf[i][t]
                denom = f + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl)
                s[i] += idf * f * (self.k1 + 1) / denom
        return s


def _split_owner_name(owner_name: str) -> tuple[str, str]:
    if "/" in owner_name:
        owner, name = owner_name.split("/", 1)
    else:
        owner, name = owner_name.split("__", 1)
    return owner, name


class RepoIndexStore:
    """Clones + chunks repos (cached to disk) and serves BM25 retrieval per (repo, sha)."""

    def __init__(self, repos_dir: Path, cache_dir: Path, max_chunks=DEFAULT_MAX_CHUNKS):
        self.repos_dir = repos_dir
        self.cache_dir = cache_dir
        self.max_chunks = max_chunks
        repos_dir.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem: dict[str, tuple[list[str], list[str]]] = {}
        self._bm25: dict[str, _BM25] = {}

    @staticmethod
    def _key(owner_name: str, sha: str) -> str:
        return f"{owner_name.replace('/', '__')}__{sha}"

    def chunk_texts(self, owner_name: str, sha: str) -> tuple[list[str], list[str]]:
        """Return (paths, chunk_texts) for a (repo, sha); clone + checkout + chunk on
        first call, then serve from the on-disk meta cache."""
        key = self._key(owner_name, sha)
        meta_f = self.cache_dir / f"{key}.json"
        if meta_f.exists():
            meta = json.loads(meta_f.read_text())
            return meta["paths"], meta["texts"]
        owner, name = _split_owner_name(owner_name)
        dest = self.repos_dir / f"{owner}__{name}"
        if not clone_repo(f"https://github.com/{owner}/{name}.git", dest):
            return [], []
        if not checkout(dest, sha):
            return [], []
        paths, texts = [], []
        for rel, body in iter_chunks(dest, self.max_chunks):
            paths.append(rel)
            texts.append(body)
        if texts:
            meta_f.write_text(json.dumps({"paths": paths, "texts": texts}))
        return paths, texts

    def build_lexical(self, owner_name: str, sha: str) -> bool:
        """Load a (repo, sha)'s chunks into memory for BM25 (clone + chunk, cached)."""
        key = self._key(owner_name, sha)
        if key in self._mem:
            return True
        paths, texts = self.chunk_texts(owner_name, sha)
        if not texts:
            return False
        self._mem[key] = (paths, texts)
        return True

    def retrieve_bm25(self, owner_name: str, sha: str, query: str, k=5, max_chars=1500) -> list[str]:
        key = self._key(owner_name, sha)
        entry = self._mem.get(key)
        if entry is None:
            return []
        _, texts = entry
        if key not in self._bm25:
            self._bm25[key] = _BM25([_tokens(t) for t in texts])
        scores = self._bm25[key].scores(_tokens(query))
        top = np.argsort(-scores)[:k]
        return [texts[i][:max_chars] for i in top]
