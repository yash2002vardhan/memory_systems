"""Dataset loaders for the biomem evals. v1: LongMemEval (pluggable for others).

LongMemEval instance fields: question_id, question_type, question, answer,
question_date, haystack_sessions (list of sessions; each session = list of
{role, content}), haystack_dates, haystack_session_ids, answer_session_ids.
"""

from __future__ import annotations

import json
from collections import defaultdict


def _stratify(data: list, n: int) -> list:
    """Round-robin across question_type buckets → even category coverage for n items.
    (The raw file is category-ordered, so data[:n] over-samples the first categories.)"""
    buckets = defaultdict(list)
    for inst in data:
        buckets[inst.get("question_type", "")].append(inst)
    cols = list(buckets.values())
    sampled, i = [], 0
    while len(sampled) < n:
        progressed = False
        for b in cols:
            if i < len(b):
                sampled.append(b[i])
                progressed = True
                if len(sampled) >= n:
                    break
        if not progressed:        # all buckets exhausted
            break
        i += 1
    return sampled


def load_longmemeval(path: str, variant: str = "s", n: int | None = None,
                     stratified: bool = False) -> list[dict]:
    """Return normalized instances: {question_id, question_type, question, answer,
    question_date, sessions, dates}. variant='oracle' keeps only evidence sessions.
    stratified=True samples evenly across question_type (instead of the first n)."""
    data = json.load(open(path))
    if n:
        data = _stratify(data, n) if stratified else data[:n]
    out = []
    for inst in data:
        sessions = inst["haystack_sessions"]
        dates = inst.get("haystack_dates") or [None] * len(sessions)
        sids = inst.get("haystack_session_ids") or list(range(len(sessions)))
        evidence = set(inst.get("answer_session_ids") or [])
        if variant == "oracle" and evidence:
            keep = [i for i, sid in enumerate(sids) if sid in evidence]
            sessions = [sessions[i] for i in keep]
            dates = [dates[i] for i in keep]
        out.append({
            "question_id": inst["question_id"],
            "question_type": inst.get("question_type", ""),
            "question": inst["question"],
            "answer": inst.get("answer", ""),
            "question_date": inst.get("question_date"),
            "sessions": sessions,
            "dates": dates,
        })
    return out
