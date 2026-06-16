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


class OpenAIEmbedder:
    """Embedding callable with a cache."""

    def __init__(self, model: str = "text-embedding-3-small"):
        from openai import OpenAI

        self.client = OpenAI()
        self.model = model
        self.cache: dict[str, list[float]] = {}

    def __call__(self, text: str) -> list[float]:
        if text not in self.cache:
            response = self.client.embeddings.create(model=self.model, input=text)
            self.cache[text] = response.data[0].embedding
        return self.cache[text]
