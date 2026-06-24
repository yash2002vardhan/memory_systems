"""ToolBench loader for Track 2 — real, general-domain agent tool-call chains.

Source: HF mirror `Yhyu13/ToolBench_toolllama_G123_dfs` (DFSDT solution paths in
ShareGPT format). Each row's assistant turns contain `Action: <tool>`; the ordered
chain of those (minus the terminal `Finish`) is a real agent step-sequence — the
ideal substrate for anticipation (each step = "fetch the next API doc").

State granularity:
  tool : the exact endpoint (e.g. `userinfo_for_instagram_cheapest`) — high entropy
  api  : the API group after the last `_for_` (e.g. `instagram_cheapest`) — recurring,
         so consecutive calls to the same API are predictable (the realistic headline)
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import urllib.parse
import urllib.request
from pathlib import Path

ROWS_API = "https://datasets-server.huggingface.co/rows"
DATASET = "Yhyu13/ToolBench_toolllama_G123_dfs"
DATA = Path(__file__).resolve().parent / "data"
FILE = DATA / "toolbench.jsonl"
_ACTION = re.compile(r"Action:\s*([A-Za-z0-9_\-]+)")


def download(n_rows: int = 3000) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(FILE, "w") as out:
        for off in range(0, n_rows, 100):
            params = urllib.parse.urlencode({"dataset": DATASET, "config": "default",
                                             "split": "train", "offset": off,
                                             "length": min(100, n_rows - off)})
            with urllib.request.urlopen(f"{ROWS_API}?{params}", timeout=120) as r:
                rows = json.load(r).get("rows", [])
            if not rows:
                break
            for item in rows:
                out.write(json.dumps({"conversations": item["row"]["conversations"]}) + "\n")
                written += 1
            print(f"  fetched {written}")
    print(f"saved {written} rows -> {FILE}")


def _actions(conversations) -> list[str]:
    acts = []
    for t in conversations:
        if t.get("from") == "assistant":
            m = _ACTION.search(t.get("value", ""))
            if m:
                acts.append(m.group(1))
    return [a for a in acts if a.lower() != "finish"]


def _state(action: str, granularity: str) -> str:
    if granularity == "api" and "_for_" in action:
        return action.rsplit("_for_", 1)[-1]
    return action


def load_chains(n: int, granularity: str = "api") -> list[list[str]]:
    """Return up to n tool-call chains (length >= 2, so they contain transitions)."""
    if not FILE.exists():
        raise SystemExit(f"no data — run: .venv/bin/python -m biomem.toolbench --download {max(n, 3000)}")
    chains = []
    for line in open(FILE):
        states = [_state(a, granularity) for a in _actions(json.loads(line)["conversations"])]
        if len(states) >= 2:
            chains.append(states)
        if len(chains) >= n:
            break
    return chains


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--download", type=int, help="fetch N rows from the HF mirror")
    a = p.parse_args()
    if a.download:
        download(a.download)
        return
    for g in ("api", "tool"):
        c = load_chains(10 ** 9, g)
        lens = [len(x) for x in c] or [0]
        distinct = len({s for x in c for s in x})
        print(f"[{g}] multi-step chains: {len(c)} | avg len {statistics.mean(lens):.1f} "
              f"| distinct states {distinct}")


if __name__ == "__main__":
    main()
