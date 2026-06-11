# ============================================================================
# COMMENTED OUT -- NOT PART OF THE TESTED V3 SYSTEM
# v1/D1-only exploration: ontology coverage over personal Claude Code
# transcripts. Informed the ontology expansion; not part of the v3 system.
# Kept for reference; uncomment to restore.
# ============================================================================

# """Step 1 of the real-data eval: parse Claude Code transcripts and measure
# ontology coverage.
#
# Walks ~/.claude/projects/*/*.jsonl, extracts genuine user messages (skipping
# tool results, sidechain/subagent traffic, slash-command noise), runs each
# through the RuleBasedExtractor, and reports:
#
# - coverage: what fraction of messages map to >=1 ontology node / a primary node
# - the state sequences each session would produce, and the transition pairs
#   available for training
# - what the uncovered messages talk about (top terms), to guide ontology
#   expansion
#
# All data stays local. Run:  python3 eval/coverage_report.py [--samples N]
# """
#
# import argparse
# import json
# import re
# import sys
# from collections import Counter
# from pathlib import Path
#
# sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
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
# STOPWORDS = set(
#     """a an the and or but if then else for while of to in on at by with from as is are was
#     were be been being it its this that these those i you we they he she my your our their
#     me us them him her can could should would will shall may might must do does did doing
#     done have has had having not no nor so such than too very just also only there here
#     what which who whom when where why how all any both each few more most other some own
#     same s t don now d ll m o re ve y ain let want make need use using get got like new
#     one two first second please thanks ok okay yes file files code project add change
#     changes implement check see look run running create same way works work working think
#     know go going right now well still sure thing things something currently""".split()
# )
#
#
# def extract_user_text(record: dict) -> str | None:
#     """Return the human-authored text of a transcript line, or None."""
#     if record.get("type") != "user" or record.get("isSidechain"):
#         return None
#     message = record.get("message") or {}
#     content = message.get("content")
#     if isinstance(content, str):
#         text = content
#     elif isinstance(content, list):
#         parts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
#         text = "\n".join(p for p in parts if p)
#     else:
#         return None
#     # Drop harness-injected sections, keep the human part.
#     text = re.sub(r"<system-reminder>.*?</system-reminder>", " ", text, flags=re.DOTALL)
#     text = text.strip()
#     if not text or text.lower().startswith(NOISE_PREFIXES):
#         return None
#     return text
#
#
# def parse_sessions() -> list[dict]:
#     """One parsed session per transcript file (chronological messages)."""
#     sessions = []
#     for path in sorted(PROJECTS_DIR.glob("*/*.jsonl")):
#         messages = []
#         with open(path) as f:
#             for line in f:
#                 try:
#                     record = json.loads(line)
#                 except json.JSONDecodeError:
#                     continue
#                 text = extract_user_text(record)
#                 if text:
#                     messages.append({"timestamp": record.get("timestamp"), "text": text})
#         if messages:
#             sessions.append({
#                 "project": path.parent.name.removeprefix("-Users-yashvardhan-Personal-Projects-"),
#                 "session_id": path.stem,
#                 "messages": messages,
#             })
#     return sessions
#
#
# def term_counts(texts: list[str]) -> Counter:
#     """Document frequency of terms across messages, ignoring pasted blobs."""
#     counts: Counter = Counter()
#     for text in texts:
#         if len(text) > 1500:  # pasted logs/JSON/output, not conversational intent
#             continue
#         text = re.sub(r"https?://\S+", " ", text.lower())
#         words = set(re.findall(r"[a-z][a-z0-9_+-]{2,}", text))
#         counts.update(w for w in words if w not in STOPWORDS and len(w) < 30)
#     return counts
#
#
# def main() -> None:
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--samples", type=int, default=8, help="uncovered message samples to print")
#     args = parser.parse_args()
#
#     extractor = RuleBasedExtractor()
#     sessions = parse_sessions()
#
#     total_msgs = covered = with_primary = 0
#     node_hits: Counter = Counter()
#     type_hits: Counter = Counter()
#     transition_pairs: Counter = Counter()
#     sequence_lengths: list[int] = []
#     uncovered_texts: list[str] = []
#
#     for session in sessions:
#         states = []
#         for msg in session["messages"]:
#             total_msgs += 1
#             result = extractor.extract(msg["text"])
#             if result.entities:
#                 covered += 1
#                 for e in result.entities:
#                     node_hits[e.name] += 1
#                     type_hits[e.type] += 1
#             else:
#                 uncovered_texts.append(msg["text"])
#             if result.primary:
#                 with_primary += 1
#                 states.append(result.primary.name)
#         sequence = dedup_consecutive(states)
#         sequence_lengths.append(len(sequence))
#         for a, b in zip(sequence, sequence[1:]):
#             transition_pairs[(a, b)] += 1
#
#     n_sessions = len(sessions)
#     usable = sum(1 for n in sequence_lengths if n >= 2)
#     projects = {s["project"] for s in sessions}
#
#     print(f"projects: {len(projects)}   sessions: {n_sessions}   user messages: {total_msgs}")
#     print(f"messages with >=1 ontology entity : {covered:>5}  ({100 * covered / total_msgs:.1f}%)")
#     print(f"messages with a primary state     : {with_primary:>5}  ({100 * with_primary / total_msgs:.1f}%)")
#     print(f"sessions usable for transitions (>=2 states): {usable}/{n_sessions} "
#           f"({100 * usable / n_sessions:.1f}%)")
#     print(f"total transition observations: {sum(transition_pairs.values())} "
#           f"({len(transition_pairs)} distinct pairs)")
#     avg_len = sum(sequence_lengths) / n_sessions if n_sessions else 0
#     print(f"avg state-sequence length per session: {avg_len:.1f}")
#
#     print("\nentity types matched:", dict(type_hits))
#     print("\ntop matched nodes:")
#     for name, count in node_hits.most_common(15):
#         print(f"  {name:<24} {count}")
#
#     print("\ntop transitions observed:")
#     for (a, b), count in transition_pairs.most_common(12):
#         print(f"  {a} -> {b}  ({count}x)")
#
#     print("\ntop terms in UNCOVERED messages (ontology-expansion candidates):")
#     for term, count in term_counts(uncovered_texts).most_common(30):
#         print(f"  {term:<24} {count}")
#
#     print(f"\nsample uncovered messages (of {len(uncovered_texts)}):")
#     for text in uncovered_texts[: args.samples]:
#         snippet = " ".join(text.split())[:140]
#         print(f"  - {snippet}")
#
#     out = Path(__file__).parent / "coverage_report.json"
#     out.write_text(json.dumps({
#         "projects": len(projects),
#         "sessions": n_sessions,
#         "messages": total_msgs,
#         "covered": covered,
#         "with_primary": with_primary,
#         "usable_sessions": usable,
#         "transition_observations": sum(transition_pairs.values()),
#         "distinct_transitions": len(transition_pairs),
#         "node_hits": dict(node_hits),
#         "top_uncovered_terms": dict(term_counts(uncovered_texts).most_common(60)),
#     }, indent=2))
#     print(f"\nfull report written to {out}")
#
#
# if __name__ == "__main__":
#     main()
