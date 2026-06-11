"""v3 hybrid extraction: LLM semantic extraction + embedding state resolution.

The e2e experiment showed the system's ceiling is extraction consistency:
regex-over-prose yielded 25% live hit rate vs 93% with structured states.
This module replaces the message->state mapping with:

1. fast path  — rule-based match (base ontology) + memo of texts already seen
2. LLM path   — gpt-4.1-mini extracts entities with *reusable, category-level*
                names (the brief's rule: "celery_tasks", not
                "celery task retry infinite loop")
3. resolution — every name is embedded; cosine >= threshold merges it into an
                existing state (entity resolution IS state normalization)

The transition layer is untouched: this only changes how raw text becomes a
Markov state. Requires `openai` (present in .venv via graphiti) and
OPENAI_API_KEY.
"""

from __future__ import annotations

import json
import re

from kgmm.extraction import Entity, Extraction, RuleBasedExtractor
from kgmm.resolution import EntityRegistry

STATE_PROMPT = """\
You label coding-agent messages with their primary state for a workflow
memory system. States must be REUSABLE CATEGORIES that recur across
different repos and tasks — never instance-specific.

Good: type_error, missing_validation, attribute_error, wrong_return_value,
      regex_handling, datetime_handling, test_execution, root_cause_analysis
Bad:  money_widget_decompress_bug, fix_line_349_in_queries_py

EXISTING states — REUSE one of these whenever it fits, only invent a new
name when none applies:
{existing}

Message:
{message}

Reply with ONLY this JSON:
{{"entities": [{{"name": "<snake_case category>", "type": "problem|technology|resolution|concept|activity", "confidence": 0.0}}]}}
List 1-3 entities, most central first. Only include confidence > 0.7.
"""


class OpenAIEmbedder:
    """Embedding callable with a cache, for EntityRegistry."""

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


class HybridExtractor:
    """Rule-based fast path, LLM for novel prose, embeddings to normalize."""

    def __init__(
        self,
        rules: RuleBasedExtractor | None = None,
        model: str = "gpt-4.1-mini",
        threshold: float = 0.85,
    ):
        from openai import OpenAI

        self.rules = rules or RuleBasedExtractor()
        self.client = OpenAI()
        self.model = model
        raw_embedder = OpenAIEmbedder()
        # embed spaced labels — "wrong output" not "wrong_output"
        self.embedder = lambda name: raw_embedder(name.replace("_", " "))
        # one shared canon: seed with the rule ontology's state-like nodes so
        # LLM names resolve toward the same vocabulary the fast path emits
        seeds = [node.name for node in {p[0] for p in self.rules._patterns}
                 if node.type in ("problem", "resolution", "activity")]
        self.registry = EntityRegistry(threshold=threshold, embedder=self.embedder,
                                       seed_names=sorted(set(seeds)))
        self._memo: dict[str, Extraction] = {}
        self.llm_calls = 0

    def _existing_states(self) -> str:
        names = sorted(self.registry._entries)[:60]
        return ", ".join(names) if names else "(none yet)"

    def extract(self, message: str) -> Extraction:
        key = " ".join(message.split())[:500]
        if key in self._memo:
            return self._memo[key]

        # fast path: a confident problem-typed rule match needs no LLM
        rule_result = self.rules.extract(message)
        if rule_result.primary and rule_result.primary.type == "problem":
            self._memo[key] = rule_result
            return rule_result

        result = self._llm_extract(message) or rule_result
        self._memo[key] = result
        return result

    def _llm_extract(self, message: str) -> Extraction | None:
        self.llm_calls += 1
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                response_format={"type": "json_object"},
                messages=[{"role": "user",
                           "content": STATE_PROMPT.format(
                               message=message[:1500],
                               existing=self._existing_states())}],
                timeout=30,
            )
            data = json.loads(response.choices[0].message.content)
        except Exception:
            return None
        entities = []
        for e in data.get("entities", []):
            name = re.sub(r"[^a-z0-9_]", "_", str(e.get("name", "")).lower()).strip("_")
            if not name or float(e.get("confidence", 0)) <= 0.7:
                continue
            canonical = self.registry.normalize(name)
            entities.append(Entity(canonical, e.get("type", "concept"),
                                   float(e["confidence"])))
        return Extraction(entities=entities) if entities else None
