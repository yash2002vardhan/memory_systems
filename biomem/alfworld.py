"""ALFWorld loader — a non-coding, long-horizon agent benchmark for the ceiling probe.

Source: `agent-eto/eto-sft-trajectory` (split alfworld), ShareGPT format — each gpt turn
carries an `Action: <action>` line. ALFWorld is embodied household task solving with strong
long-range dependencies (take an object, carry it, place it many steps later), and a
high-entropy action vocabulary — exactly where a long-history sequence model could beat a
last-1/2-state n-gram, if anywhere.

State granularity:
  verb   : the action type (go/take/put/open/heat/...) — low entropy
  action : verb + object/location TYPES, instance numbers stripped
           (e.g. `take:toiletpaper:toilet`) — high entropy, long-range-dependent
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
FILE = DATA / "alfworld_sft.json"
URL = ("https://huggingface.co/datasets/agent-eto/eto-sft-trajectory/"
       "resolve/main/data/alfworld_sft.json")
_ACTION = re.compile(r"Action:\s*(.+)", re.I)
_STOP = {"to", "the", "a", "an", "from", "with", "in/on", "some", "of", "at", "on", "in"}


def download() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    print(f"downloading {URL} ...")
    urllib.request.urlretrieve(URL, FILE)
    print(f"saved -> {FILE}")


def _actions(conversations) -> list[str]:
    acts = []
    for t in conversations:
        if t.get("from") == "gpt":
            m = _ACTION.search(t.get("value", ""))
            if m:
                acts.append(m.group(1).strip().splitlines()[0].strip())
    return acts


def _state(action: str, granularity: str) -> str:
    if granularity == "verb":
        toks = action.split()
        return toks[0].lower() if toks else "act"
    toks = [w for w in action.lower().split() if not w.isdigit() and w not in _STOP]
    return ":".join(toks) if toks else "act"


def load_chains(n: int, granularity: str = "action") -> list[list[str]]:
    """Up to n ALFWorld action chains (length >= 2)."""
    if not FILE.exists():
        raise SystemExit("no data — run: .venv/bin/python -m biomem.alfworld --download")
    data = json.load(open(FILE))
    chains = []
    for d in data:
        seq = [_state(a, granularity) for a in _actions(d["conversations"])]
        if len(seq) >= 2:
            chains.append(seq)
        if len(chains) >= n:
            break
    return chains


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    if a.download:
        download()
        return
    for g in ("verb", "action"):
        c = load_chains(10 ** 9, g)
        lens = [len(x) for x in c] or [0]
        distinct = len({s for x in c for s in x})
        print(f"[{g}] chains {len(c)} | avg len {statistics.mean(lens):.1f} "
              f"| distinct states {distinct}")


if __name__ == "__main__":
    main()
