"""OpenAI embedding callable with an in-process cache.

Used everywhere v8 needs a vector: the per-episode task embedding, the per-step
embeddings, the rolling task vector, and the state->entity linker. One width
(text-embedding-3-small, 1536-d) end to end. Requires OPENAI_API_KEY (loaded
from ~/.openai_key by graphiti_backend on import).

In the main tree this lived in `kgmm/llm_extraction.py` alongside the LLM
extractor; v8 only needs the embedder, so it is extracted standalone here with
no dependency on the entity-resolution machinery.
"""

from __future__ import annotations

import os


class OpenAIEmbedder:
    """Embedding callable with a cache.

    Model and endpoint are overridable so the SAME embedding model can back both
    arms of a comparison: set OPENAI_EMBED_MODEL / OPENAI_EMBED_BASE_URL to point
    at, e.g., an Ollama OpenAI-compatible endpoint matching Supermemory local's
    embedder. Defaults are unchanged (text-embedding-3-small on the OpenAI API).
    """

    def __init__(self, model: str | None = None, base_url: str | None = None,
                 api_key: str | None = None):
        from openai import OpenAI

        self.model = model or os.environ.get("OPENAI_EMBED_MODEL", "text-embedding-3-small")
        base_url = base_url or os.environ.get("OPENAI_EMBED_BASE_URL")
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if base_url:
            self.client = OpenAI(base_url=base_url, api_key=key or "ollama")
        else:
            self.client = OpenAI(api_key=key) if key else OpenAI()
        self.cache: dict[str, list[float]] = {}

    def __call__(self, text: str) -> list[float]:
        if text not in self.cache:
            response = self.client.embeddings.create(model=self.model, input=text)
            self.cache[text] = response.data[0].embedding
        return self.cache[text]

    def embed_many(self, texts, batch: int = 64) -> list[list[float]]:
        """Batched embedding for bulk indexing."""
        out: list[list[float]] = []
        texts = list(texts)
        for i in range(0, len(texts), batch):
            resp = self.client.embeddings.create(model=self.model, input=texts[i:i + batch])
            out.extend(d.embedding for d in resp.data)
        return out
