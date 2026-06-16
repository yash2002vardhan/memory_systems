"""Graphiti / Neo4j content backend.

Division of labor (what the v1 quality eval proved is needed):
- kgmm transition layer  -> WHEN to fetch and FOR WHAT (the prediction)
- Graphiti + Neo4j       -> WHAT the bundle contains: real episode content,
  LLM-extracted entities and relationship facts, the StateAnchor / Step nodes
  the v8 retriever walks.

The v8 graph lives in the `kgmm-neo4j` Docker container (bolt://localhost:7688).
On import this loads OPENAI_API_KEY from ~/.openai_key if not already set
(Graphiti's default extraction LLM is gpt-4.1-mini + text-embedding-3-small).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

if not os.environ.get("OPENAI_API_KEY"):
    _key_file = Path.home() / ".openai_key"
    if _key_file.exists():
        os.environ["OPENAI_API_KEY"] = _key_file.read_text().strip()

NEO4J_URI = "bolt://localhost:7688"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "kgmm-v2-password"


def group_id(repo: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "-", repo)[:80]


def make_graphiti():
    from graphiti_core import Graphiti
    from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig

    # full-width text-embedding-3-small (Graphiti defaults to a 1024 truncation;
    # we standardize on the native 1536 so every component — linker, retriever,
    # Graphiti search — shares one width)
    embedder = OpenAIEmbedder(config=OpenAIEmbedderConfig(
        embedding_model="text-embedding-3-small", embedding_dim=1536))
    return Graphiti(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, embedder=embedder)
