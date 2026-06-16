"""Supermemory client (stdlib only) — the reactive baseline v8 is measured
against. Only the four functions the v8 harness uses are kept here; the v1
ingest/run experiment code is omitted.

Key resolution: SUPERMEMORY_API_KEY env var, else ~/.supermemory_key.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from time import perf_counter

API_BASE = "https://api.supermemory.ai"


def api_key() -> str:
    key = os.environ.get("SUPERMEMORY_API_KEY", "").strip()
    if not key:
        key_file = Path.home() / ".supermemory_key"
        if key_file.exists():
            key = key_file.read_text().strip()
    if not key:
        sys.exit("No API key. export SUPERMEMORY_API_KEY=... or write it to ~/.supermemory_key")
    return key


def sm_request(path: str, payload: dict, key: str, retries: int = 2) -> tuple[dict, float]:
    """POST JSON, return (response, wall_seconds). Retries on 429/5xx."""
    body = json.dumps(payload).encode()
    request = urllib.request.Request(
        API_BASE + path,
        data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(retries + 1):
        t0 = perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=60) as resp:
                return json.loads(resp.read()), perf_counter() - t0
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < retries:
                time.sleep(2 * (attempt + 1))
                continue
            detail = e.read().decode(errors="replace")[:300]
            raise RuntimeError(f"Supermemory API error {e.code} on {path}: {detail}") from e
        except (TimeoutError, urllib.error.URLError, OSError) as e:
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
                continue
            raise RuntimeError(f"Supermemory API unreachable on {path}: {e}") from e
    raise AssertionError("unreachable")


def response_text(data: dict) -> str:
    """Pull retrieved memory text out of the search response, shape-tolerantly."""
    parts = []
    for result in data.get("results", []) or []:
        if isinstance(result, str):
            parts.append(result)
            continue
        for field in ("memory", "summary", "content", "text"):
            value = result.get(field)
            if isinstance(value, str) and value:
                parts.append(value)
                break
        for chunk in result.get("chunks", []) or []:
            if isinstance(chunk, dict) and isinstance(chunk.get("content"), str):
                parts.append(chunk["content"])
    return "\n".join(parts)


def percentile(values, p):
    return statistics.quantiles(values, n=100)[p - 1] if len(values) >= 2 else values[0]
