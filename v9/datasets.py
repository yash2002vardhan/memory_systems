"""The two public agent-trajectory datasets, and the state sequences v8 learns.

SWE-smith  (SWE-agent + Claude 3.7 on GitHub issues) and
OpenHands   (nvidia/SWE-Hero, a different framework + model + real repos).

For each trajectory v8 builds a state sequence:
  - a TOPIC state from the issue text, via a RuleBasedExtractor over an
    ontology INDUCED from the training issues (induce_ontology) — no leakage,
    no hand-written ontology, and
  - ACTIVITY states from the agent's tool calls (view -> code_exploration,
    pytest -> test_execution, ...).

Raw `.jsonl` downloads are read from the repo's existing `eval/data/` so this
folder doesn't re-download multi-hundred-MB datasets. `load_dataset(ds)` is the
unified adapter the harness calls; both datasets normalize to
{repo, states, texts, issue}.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

from v8.ontology import OntologyNode
from v8.extraction import RuleBasedExtractor
from v8.transitions import dedup_consecutive

# reuse the already-downloaded raw datasets in the main tree
_DATA = Path(__file__).resolve().parent.parent / "eval" / "data"
SWE_DATA_FILE = _DATA / "swe_smith.jsonl"
OH_DATA_FILE = _DATA / "openhands.jsonl"
ROWS_API = "https://datasets-server.huggingface.co/rows"
TRAIN_FRACTION = 0.7


# =============================================================================
# Agent tool calls -> activity states (shared by both datasets)
# =============================================================================

_EXPLORE_RE = re.compile(r"^\s*(find|grep|cat|ls|head|tail|tree|rg|wc)\b")
_TEST_RE = re.compile(r"pytest|py\.test|unittest|tox\b")
_INSTALL_RE = re.compile(r"pip3? install|uv add|poetry add")
_GIT_RE = re.compile(r"\bgit\b")


def bash_state(command: str) -> str:
    command = command.strip().lower()
    if _TEST_RE.search(command):
        return "test_execution"
    if _EXPLORE_RE.match(command):
        return "code_exploration"
    if _INSTALL_RE.search(command):
        return "dependency_install"
    if _GIT_RE.search(command):
        return "git_operations"
    return "script_execution"


def swe_step_state(tool: str, cmd: str) -> str | None:
    """SWE-agent (str_replace_editor / bash / submit) -> state."""
    if tool == "str_replace_editor":
        return "code_exploration" if cmd == "view" else "code_editing"
    if tool == "bash":
        return bash_state(cmd)
    if tool == "submit":
        return "submission"
    return None


def mapped_state(tool: str, cmd: str) -> str | None:
    """OpenHands (str_replace_editor / execute_bash / browse / finish) -> state.
    The entire "shipped adapter" for OpenHands — ~10 lines."""
    if tool == "str_replace_editor":
        return "code_exploration" if cmd == "view" else "code_editing"
    if tool == "execute_bash":
        return bash_state(cmd)
    if tool == "browse":
        return "web_research"
    if tool == "finish":
        return "submission"
    return None  # `think` is a logging tool, not an action


# =============================================================================
# Data-driven ontology induction (topic states from train issues only)
# =============================================================================

CODE_NOISE = set(
    """the and for with this that from not are was were has have can will would
    should could when where what which while these those there here other some
    all any each only also just like make made using used use get got set new
    you your they their our its his her been being than then them how why does
    did doing done into over under after before about above below between
    self def return none true false value values object type types item items
    result results list dict args kwargs params method methods function functions
    class classes call calls line lines code file files repository issue problem
    expected actual behavior example following seems work works working correctly
    output input test tests testing case cases instead trying tried error_msg
    print import data name names key keys way need bug fix""".split()
)

PROBLEM_RE = re.compile(
    r"error|exception|fail|invalid|incorrect|wrong|crash|broken|unexpected|"
    r"missing|leak|conflict|infinite|regression|traceback"
)


def induce_ontology(train_issues: list[str], min_df: int = 4, max_nodes: int = 100):
    """Mine ontology nodes from TRAIN issues only (no test leakage).

    Document frequency over unigrams + bigrams; type assignment is heuristic:
    error-ish terms -> problem, identifier-shaped terms -> technology, else drop.
    """
    df: Counter = Counter()
    for issue in train_issues:
        text = issue.lower()
        words = [w.strip("_.-") for w in re.findall(r"[a-z_][a-z0-9_.-]{2,}", text)]
        words = [w for w in words if w and w not in CODE_NOISE and len(w) < 30]
        grams = set(words)
        grams.update(f"{a} {b}" for a, b in zip(words, words[1:]))
        df.update(grams)

    # ceiling guards against shared boilerplate; floor against one-off noise
    max_df = max(min_df, int(0.4 * len(train_issues)))
    candidates = [(term, n) for term, n in df.most_common() if min_df <= n <= max_df]
    kept: list[str] = []
    for term, n in candidates:
        if len(kept) >= max_nodes:
            break
        if " " not in term and any(term in big for big in kept if " " in big):
            continue
        kept.append(term)

    nodes = []
    for term in kept:
        if PROBLEM_RE.search(term):
            type_ = "problem"
        elif re.search(r"[_.\-\d]", term.replace(" ", "")):
            # identifier-shaped = appeared in code-like form; plain English
            # prose terms make meaningless states and are dropped
            type_ = "technology"
        else:
            continue
        nodes.append(OntologyNode(term.replace(" ", "_").replace(".", "_"), type_, (term,)))
    return tuple(nodes)


# =============================================================================
# SWE-smith loader
# =============================================================================

SWE_DATASET = "SWE-bench/SWE-smith-trajectories"


def swe_download(n_rows: int) -> None:
    SWE_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(SWE_DATA_FILE, "w") as out:
        for offset in range(0, n_rows, 100):
            params = urllib.parse.urlencode({
                "dataset": SWE_DATASET, "config": "default", "split": "tool",
                "offset": offset, "length": min(100, n_rows - offset),
            })
            with urllib.request.urlopen(f"{ROWS_API}?{params}", timeout=120) as resp:
                payload = json.load(resp)
            for item in payload.get("rows", []):
                row = item["row"]
                messages = json.loads(row["messages"])
                issue, steps = "", []
                for m in messages:
                    if m["role"] == "user" and not issue:
                        content = m.get("content")
                        if isinstance(content, list):
                            issue = " ".join(b.get("text", "") for b in content
                                             if isinstance(b, dict))
                        else:
                            issue = str(content or "")
                        match = re.search(r"<pr_description>(.*?)</pr_description>",
                                          issue, re.DOTALL)
                        if match:
                            issue = match.group(1)
                    if m["role"] != "assistant":
                        continue
                    text = m.get("content")
                    text = text if isinstance(text, str) else ""
                    for call in m.get("tool_calls") or []:
                        fn = call.get("function", {})
                        try:
                            args = json.loads(fn.get("arguments") or "{}")
                        except json.JSONDecodeError:
                            args = {}
                        steps.append({
                            "tool": fn.get("name", ""),
                            "cmd": str(args.get("command", ""))[:200],
                            "text": " ".join(text.split())[:300],
                        })
                out.write(json.dumps({
                    "instance_id": row["instance_id"],
                    "repo": row["instance_id"].split(".")[0],
                    "resolved": row.get("resolved"),
                    "issue": " ".join(issue.split())[:2000],
                    "steps": steps,
                }) + "\n")
                written += 1
            print(f"  fetched {written} trajectories...")
    print(f"saved {written} trajectories to {SWE_DATA_FILE}")


def _swe_load_raw():
    raw = [json.loads(line) for line in open(SWE_DATA_FILE)]
    split = int(len(raw) * TRAIN_FRACTION)
    return raw[:split], raw[split:]


def _swe_to_trajectory(t: dict, extractor: RuleBasedExtractor) -> dict | None:
    states = []
    primary = extractor.extract(t["issue"]).primary
    if primary:
        states.append(primary.name)
    step_texts = []
    for step in t["steps"]:
        state = swe_step_state(step["tool"], step["cmd"])
        if state:
            states.append(state)
            step_texts.append(step["text"] or step["cmd"])
    if len(dedup_consecutive(states)) < 3:
        return None
    return {"repo": t["repo"], "states": states, "texts": step_texts,
            "issue": t["issue"], "instance_id": t["instance_id"]}


def swe_load_trajectories():
    """Induce the ontology from train issues, then sequence both splits with it."""
    raw_train, raw_test = _swe_load_raw()
    ontology = induce_ontology([t["issue"] for t in raw_train])
    extractor = RuleBasedExtractor(ontology)
    train = [x for x in (_swe_to_trajectory(t, extractor) for t in raw_train) if x]
    test = [x for x in (_swe_to_trajectory(t, extractor) for t in raw_test) if x]

    cov_train = sum(extractor.extract(t["issue"]).primary is not None for t in train)
    cov_test = sum(extractor.extract(t["issue"]).primary is not None for t in test)
    print(f"induced ontology: {len(ontology)} nodes from {len(raw_train)} train issues")
    print(f"issue topic-state coverage: train {cov_train}/{len(train)}, "
          f"test {cov_test}/{len(test)}")
    return train, test


# =============================================================================
# OpenHands loader
# =============================================================================

OH_DATASET = "nvidia/SWE-Hero-openhands-trajectories"


def _clean_issue(text: str) -> str:
    text = re.sub(r"<uploaded_files>.*?</uploaded_files>", " ", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    return " ".join(text.split())[:2000]


def oh_download(n_rows: int) -> None:
    OH_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(OH_DATA_FILE, "w") as out:
        for offset in range(0, n_rows, 20):
            params = urllib.parse.urlencode({
                "dataset": OH_DATASET, "config": "default", "split": "train",
                "offset": offset, "length": min(20, n_rows - offset),
            })
            with urllib.request.urlopen(f"{ROWS_API}?{params}", timeout=120) as resp:
                payload = json.load(resp)
            for item in payload.get("rows", []):
                row = item["row"]
                messages = row["trajectory"]
                issue, steps = "", []
                for m in messages:
                    if m["role"] == "user" and not issue:
                        content = m.get("content")
                        issue = _clean_issue(content if isinstance(content, str) else str(content))
                    if m["role"] != "assistant":
                        continue
                    text = m.get("content")
                    text = " ".join(text.split())[:300] if isinstance(text, str) else ""
                    for call in m.get("tool_calls") or []:
                        fn = call.get("function", {})
                        try:
                            args = json.loads(fn.get("arguments") or "{}")
                        except json.JSONDecodeError:
                            args = {}
                        steps.append({
                            "tool": fn.get("name", ""),
                            "cmd": str(args.get("command", ""))[:200],
                            "text": text,
                        })
                out.write(json.dumps({
                    "instance_id": row["instance_id"],
                    "repo": row["repo"],
                    "issue": issue,
                    "steps": steps,
                }) + "\n")
                written += 1
            print(f"  fetched {written}...")
    print(f"saved {written} OpenHands trajectories to {OH_DATA_FILE}")


def oh_load_split():
    raw = [json.loads(line) for line in open(OH_DATA_FILE)]
    split = int(len(raw) * TRAIN_FRACTION)
    return raw[:split], raw[split:]


def oh_sequence(t: dict, state_fn, extractor) -> list[str]:
    states = []
    primary = extractor.extract(t["issue"]).primary
    if primary:
        states.append(primary.name)
    for step in t["steps"]:
        s = state_fn(step["tool"], step["cmd"])
        if s:
            states.append(s)
    return dedup_consecutive(states)


# =============================================================================
# Unified adapter
# =============================================================================

def load_dataset(ds: str):
    """Return (train, test) lists of {repo, states, texts, issue}, filtered to
    trajectories with >= 4 distinct consecutive states."""
    if ds == "swe":
        train, test = swe_load_trajectories()
    else:
        raw_train, raw_test = oh_load_split()
        extractor = RuleBasedExtractor(induce_ontology([t["issue"] for t in raw_train]))

        def adapt(t):
            return {"repo": t["repo"], "states": oh_sequence(t, mapped_state, extractor),
                    "texts": [s["text"] for s in t["steps"]], "issue": t["issue"],
                    "instance_id": t["instance_id"]}

        train, test = [adapt(t) for t in raw_train], [adapt(t) for t in raw_test]
    train = [t for t in train if len(dedup_consecutive(t["states"])) >= 4]
    test = [t for t in test if len(dedup_consecutive(t["states"])) >= 4]
    return train, test
