"""Track 1 — LongMemEval recall accuracy.

Builds a biomem MemorySystem per instance, ingests the haystack sessions (episodic +
consolidation), answers the question, and writes hypotheses in the benchmark's
format. Scoring uses the UPSTREAM judge (we don't reinvent it):

  python3 src/evaluation/evaluate_qa.py gpt-4o <out.jsonl> <data.json>
  python3 src/evaluation/print_qa_metrics.py gpt-4o <out.jsonl>.log <data.json>

Arms:
  (default)   full biomem: episodic + semantic(consolidation) + fact-aware reader
  --baseline  flat RAG: episodic dense retrieval only (no consolidation, no facts)

Usage:
  python -m biomem.eval_lme --data DATA.json --variant {oracle,s} --n N [--baseline]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biomem.datasets import load_longmemeval
from biomem.memory import MemorySystem

DATA_DIR = Path(__file__).resolve().parent / "data"


def run(data: str, variant: str, n: int, baseline: bool,
        balanced: bool = False) -> None:
    insts = load_longmemeval(data, variant, n, stratified=balanced)
    rows = []
    for i, inst in enumerate(insts):
        m = MemorySystem()
        m.ingest(inst["sessions"], inst["dates"], consolidate=not baseline)
        hyp = m.answer(inst["question"], inst["question_date"], use_facts=not baseline)
        rows.append({"question_id": inst["question_id"], "hypothesis": hyp})
        print(f"  {i + 1}/{len(insts)} [{inst['question_type']}] -> {hyp[:80]}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    arm = "flat" if baseline else "biomem"
    if balanced:
        arm += "_bal"
    out = DATA_DIR / f"hyp_{variant}_{arm}.jsonl"
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"\nwrote {len(rows)} hypotheses -> {out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="path to longmemeval_*.json")
    p.add_argument("--variant", choices=("oracle", "s", "m"), default="s")
    p.add_argument("--n", type=int, default=None, help="subset size (instances)")
    p.add_argument("--baseline", action="store_true", help="flat episodic-only RAG arm")
    p.add_argument("--balanced", action="store_true", help="A1: sample evenly across question_type")
    a = p.parse_args()
    run(a.data, a.variant, a.n, a.baseline, a.balanced)


if __name__ == "__main__":
    main()
