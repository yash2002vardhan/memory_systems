"""Provider config for biomem — OpenAI or Gemini (via Gemini's OpenAI-compatible API).

Auto-detects Gemini if GEMINI_API_KEY (env) or ~/.gemini_key exists; else OpenAI.
Force with BIOMEM_PROVIDER=gemini|openai. Models overridable via BIOMEM_CHAT_MODEL /
BIOMEM_EMBED_MODEL. All calls go through the OpenAI SDK (Gemini just changes base_url).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"


def _key(env: str, fname: str) -> str:
    v = os.environ.get(env, "").strip()
    if not v:
        f = Path.home() / fname
        if f.exists():
            v = f.read_text().strip()
    return v


def config() -> dict:
    prov = os.environ.get("BIOMEM_PROVIDER") or (
        "gemini" if _key("GEMINI_API_KEY", ".gemini_key") else "openai")
    if prov == "gemini":
        return {"provider": "gemini", "base_url": GEMINI_BASE,
                "api_key": _key("GEMINI_API_KEY", ".gemini_key"),
                "chat_model": os.environ.get("BIOMEM_CHAT_MODEL", "gemini-2.0-flash"),
                "embed_model": os.environ.get("BIOMEM_EMBED_MODEL", "text-embedding-004")}
    return {"provider": "openai", "base_url": None,
            "api_key": _key("OPENAI_API_KEY", ".openai_key"),
            "chat_model": os.environ.get("BIOMEM_CHAT_MODEL", "gpt-4o-mini"),
            "embed_model": os.environ.get("BIOMEM_EMBED_MODEL", "text-embedding-3-small")}


def _client():
    from openai import OpenAI
    c = config()
    if c["base_url"]:
        return OpenAI(base_url=c["base_url"], api_key=c["api_key"])
    return OpenAI(api_key=c["api_key"]) if c["api_key"] else OpenAI()


class LocalEmbedder:
    """Free, offline embeddings via fastembed (bge). Decoupled from the LLM provider
    so embeddings never depend on a chat API's embedding-model quirks."""

    def __init__(self, model: str = "BAAI/bge-base-en-v1.5"):
        from fastembed import TextEmbedding
        # persistent cache (macOS purges /var/folders temp, corrupting the default cache)
        cache_dir = os.environ.get("FASTEMBED_CACHE", str(Path.home() / ".cache" / "fastembed"))
        self.model = TextEmbedding(model_name=model, cache_dir=cache_dir)
        self.cache: dict[str, list[float]] = {}

    def __call__(self, text: str) -> list[float]:
        if text not in self.cache:
            self.cache[text] = next(iter(self.model.embed([text]))).tolist()
        return self.cache[text]


def make_embedder():
    """Default = local fastembed (free, robust). Set BIOMEM_EMBED_PROVIDER=api to use
    the chat provider's embedding endpoint instead."""
    if os.environ.get("BIOMEM_EMBED_PROVIDER", "local") == "local":
        return LocalEmbedder(os.environ.get("BIOMEM_LOCAL_EMBED_MODEL", "BAAI/bge-base-en-v1.5"))
    from v8.embedder import OpenAIEmbedder
    c = config()
    return OpenAIEmbedder(model=c["embed_model"], base_url=c["base_url"], api_key=c["api_key"])


_RERANKER = None


def make_reranker():
    """Local, free cross-encoder reranker (fastembed bge-reranker-base) — the same
    model Supermemory uses. Module-cached (one load per process). Returns a callable
    (query, list[str]) -> list[float] relevance scores."""
    global _RERANKER
    if _RERANKER is None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        model_name = os.environ.get("BIOMEM_RERANK_MODEL", "BAAI/bge-reranker-base")
        cache_dir = os.environ.get("FASTEMBED_CACHE", str(Path.home() / ".cache" / "fastembed"))
        model = TextCrossEncoder(model_name=model_name, cache_dir=cache_dir)

        def _rerank(query: str, docs: list[str]) -> list[float]:
            return list(model.rerank(query, docs)) if docs else []

        _RERANKER = _rerank
    return _RERANKER


def chat(system: str, user: str) -> str:
    r = _client().chat.completions.create(
        model=config()["chat_model"],
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        timeout=60)
    return (r.choices[0].message.content or "").strip()


def chat_json(prompt: str) -> dict:
    kwargs = {"model": config()["chat_model"],
              "messages": [{"role": "user", "content": prompt}], "timeout": 60}
    try:
        r = _client().chat.completions.create(response_format={"type": "json_object"}, **kwargs)
    except Exception:
        r = _client().chat.completions.create(**kwargs)   # provider may not support json mode
    text = (r.choices[0].message.content or "").strip()
    text = re.sub(r"^```(json)?|```$", "", text, flags=re.MULTILINE).strip()
    return json.loads(text[text.index("{"):text.rindex("}") + 1])
