# ============================================================================
# COMMENTED OUT -- NOT PART OF THE TESTED V3 SYSTEM
# D1 (personal Claude Code transcript) parsing, used only by the v1/D1
# evals above. The v3 system uses SWE-agent trajectories (eval/v1/swe_eval.py).
# Kept for reference; uncomment to restore.
# ============================================================================

# """Shared transcript parsing for the real-data eval.
#
# Turns Claude Code session transcripts (~/.claude/projects/*/*.jsonl) into
# chronological event streams:
#
# - user events    — human-authored message text (tool results, sidechains,
#   and slash-command noise filtered out)
# - assistant turns — consecutive assistant records collapsed into one event
#   carrying the turn's *dominant tool activity* (code_editing, test_execution,
#   ...). One state per turn keeps sequences message-paced instead of letting
#   hundreds of raw tool calls flood the Markov chain with edit/read churn.
#
# States from user text come from the RuleBasedExtractor; states from tool
# usage come from TOOL_STATE mapping below. Both land in the same ontology.
# """
#
# from __future__ import annotations
#
# import json
# import re
# from collections import Counter
# from dataclasses import dataclass, field
# from datetime import datetime
# from pathlib import Path
#
# from kgmm.extraction import RuleBasedExtractor
# from kgmm.transitions import dedup_consecutive
#
# PROJECTS_DIR = Path.home() / ".claude" / "projects"
#
# NOISE_PREFIXES = (
#     "caveat:",
#     "<command-name>",
#     "<local-command",
#     "<bash-input>",
#     "[request interrupted",
# )
#
# _BASH_STATES = (
#     (re.compile(r"pytest|npm test|yarn test|jest|go test|unittest|vitest"), "test_execution"),
#     (re.compile(r"\bgit\b"), "git_operations"),
#     (re.compile(r"pip3? install|npm install|yarn add|uv add|poetry add|pnpm add"), "dependency_install"),
#     (re.compile(r"docker"), "docker"),
#     (re.compile(r"python3? \S+\.py|node \S+\.[mc]?js|npm run|yarn dev|uvicorn|streamlit run|uv run"),
#      "script_execution"),
# )
#
# _TOOL_STATES = {
#     "Edit": "code_editing",
#     "Write": "code_editing",
#     "MultiEdit": "code_editing",
#     "NotebookEdit": "code_editing",
#     "Read": "code_exploration",
#     "Grep": "code_exploration",
#     "Glob": "code_exploration",
#     "LS": "code_exploration",
#     "WebSearch": "web_research",
#     "WebFetch": "web_research",
# }
#
#
# def tool_state(name: str, tool_input: dict) -> str | None:
#     if name in _TOOL_STATES:
#         return _TOOL_STATES[name]
#     if name == "Bash":
#         command = str(tool_input.get("command", "")).lower()
#         for pattern, state in _BASH_STATES:
#             if pattern.search(command):
#                 return state
#     return None
#
#
# @dataclass
# class Event:
#     kind: str  # "user" | "assistant_turn"
#     timestamp: float
#     text: str = ""          # user events
#     state: str | None = None  # assistant turns: dominant tool activity
#
#
# @dataclass
# class Session:
#     project: str
#     session_id: str
#     start: float
#     events: list[Event] = field(default_factory=list)
#
#
# def _epoch(record: dict, fallback: float) -> float:
#     raw = record.get("timestamp")
#     if not raw:
#         return fallback
#     try:
#         return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
#     except ValueError:
#         return fallback
#
#
# def extract_user_text(record: dict) -> str | None:
#     if record.get("type") != "user" or record.get("isSidechain"):
#         return None
#     content = (record.get("message") or {}).get("content")
#     if isinstance(content, str):
#         text = content
#     elif isinstance(content, list):
#         parts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
#         text = "\n".join(p for p in parts if p)
#     else:
#         return None
#     text = re.sub(r"<system-reminder>.*?</system-reminder>", " ", text, flags=re.DOTALL).strip()
#     if not text or text.lower().startswith(NOISE_PREFIXES):
#         return None
#     return text
#
#
# def _assistant_tool_states(record: dict) -> list[str]:
#     if record.get("type") != "assistant" or record.get("isSidechain"):
#         return []
#     content = (record.get("message") or {}).get("content")
#     if not isinstance(content, list):
#         return []
#     states = []
#     for block in content:
#         if isinstance(block, dict) and block.get("type") == "tool_use":
#             state = tool_state(block.get("name", ""), block.get("input") or {})
#             if state:
#                 states.append(state)
#     return states
#
#
# def parse_sessions(projects_dir: Path = PROJECTS_DIR) -> list[Session]:
#     sessions = []
#     for path in sorted(projects_dir.glob("*/*.jsonl")):
#         events: list[Event] = []
#         turn_states: Counter = Counter()
#         turn_ts = 0.0
#         last_ts = 0.0
#
#         def flush_turn() -> None:
#             nonlocal turn_states
#             if turn_states:
#                 dominant = turn_states.most_common(1)[0][0]
#                 events.append(Event("assistant_turn", turn_ts, state=dominant))
#                 turn_states = Counter()
#
#         with open(path) as f:
#             for line in f:
#                 try:
#                     record = json.loads(line)
#                 except json.JSONDecodeError:
#                     continue
#                 last_ts = _epoch(record, last_ts)
#                 text = extract_user_text(record)
#                 if text is not None:
#                     flush_turn()
#                     events.append(Event("user", last_ts, text=text))
#                     continue
#                 states = _assistant_tool_states(record)
#                 if states:
#                     if not turn_states:
#                         turn_ts = last_ts
#                     turn_states.update(states)
#         flush_turn()
#
#         if any(e.kind == "user" for e in events):
#             sessions.append(Session(
#                 project=path.parent.name.removeprefix("-Users-yashvardhan-Personal-Projects-"),
#                 session_id=path.stem,
#                 start=events[0].timestamp,
#                 events=events,
#             ))
#     return sessions
#
#
# @dataclass
# class StateEvent:
#     state: str
#     timestamp: float
#     kind: str       # "user" | "assistant_turn"
#     text: str = ""  # original message text for user events
#
#
# def state_events(session: Session, extractor: RuleBasedExtractor) -> list[StateEvent]:
#     """Chronological state events, consecutive-deduplicated on state."""
#     raw: list[StateEvent] = []
#     for event in session.events:
#         if event.kind == "user":
#             primary = extractor.extract(event.text).primary
#             if primary:
#                 raw.append(StateEvent(primary.name, event.timestamp, "user", event.text))
#         elif event.state:
#             raw.append(StateEvent(event.state, event.timestamp, "assistant_turn"))
#     deduped = dedup_consecutive([e.state for e in raw])
#     out, i = [], 0
#     for ev in raw:
#         if i < len(deduped) and ev.state == deduped[i]:
#             out.append(ev)
#             i += 1
#     return out
#
#
# def state_sequence(session: Session, extractor: RuleBasedExtractor) -> list[tuple[str, float]]:
#     """Chronological (state, timestamp) pairs, consecutive-deduplicated."""
#     return [(e.state, e.timestamp) for e in state_events(session, extractor)]
