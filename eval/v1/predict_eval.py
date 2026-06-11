# ============================================================================
# COMMENTED OUT -- NOT PART OF THE TESTED V3 SYSTEM
# v1/D1-only replay eval (prediction on personal transcripts). The v3
# system's prediction numbers come from eval/v1/swe_eval.py --eval (D2).
# Kept for reference; uncomment to restore.
# ============================================================================

# """Step 2 of the real-data eval: predict-then-reveal on real session transcripts.
#
# Protocol:
# - Sessions (user messages + assistant tool activity) become state sequences.
# - Chronological 70/30 split: the first 70% of sessions warm up the
#   transition model; the rest are evaluated *prequentially* — at each step
#   the model predicts the next state, the true next state is revealed and
#   scored, and only then is the transition learned.
# - Each project acts as a "user" scope, so the personal/global blending and
#   cold-start machinery is exercised exactly as designed.
#
# Methods compared on identical streams:
# - markov      — blended per-project + global transition probabilities (ours)
# - uncond      — predict the globally most frequent next-states (ignores source)
# - previous    — predict a return to the previous state (top-1 only)
# - random      — analytic expectation: k / |states seen so far|
#
# Metrics: top-1 / top-3 accuracy, and the prefetch view — among steps where
# the gate fires (max p >= 0.4), how often the arriving state was prefetched.
#
# Run:  python3 eval/predict_eval.py
# """
#
# import sys
# from collections import Counter
# from pathlib import Path
#
# sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
#
# from kgmm.extraction import RuleBasedExtractor
# from kgmm.graph import GLOBAL, GraphStore
# from kgmm.transitions import TransitionModel
# from eval.common.transcripts import parse_sessions, state_sequence
#
# TRAIN_FRACTION = 0.7
# GATE_P = 0.4
# MIN_SEQUENCE = 3
#
#
# def main() -> None:
#     extractor = RuleBasedExtractor()
#     sessions = parse_sessions()
#     sequenced = [
#         (s, state_sequence(s, extractor))
#         for s in sorted(sessions, key=lambda s: s.start)
#     ]
#     sequenced = [(s, seq) for s, seq in sequenced if len(seq) >= MIN_SEQUENCE]
#
#     lengths = [len(seq) for _, seq in sequenced]
#     print(f"sessions with >= {MIN_SEQUENCE} states: {len(sequenced)} "
#           f"(avg sequence length {sum(lengths) / len(lengths):.1f}, max {max(lengths)})")
#
#     split = int(len(sequenced) * TRAIN_FRACTION)
#     train, test = sequenced[:split], sequenced[split:]
#     n_eval = sum(len(seq) - 1 for _, seq in test)
#     print(f"train sessions: {len(train)}   test sessions: {len(test)}   "
#           f"eval transitions: {n_eval}\n")
#
#     store = GraphStore()
#     model = TransitionModel(store)
#     successor_freq: Counter = Counter()  # for the unconditional baseline
#     seen_states: set[str] = set()
#
#     for session, seq in train:
#         states = [s for s, _ in seq]
#         model.process_session(session.project, states, now=seq[-1][1])
#         successor_freq.update(states[1:])
#         seen_states.update(states)
#
#     score = {m: Counter() for m in ("markov", "uncond", "previous")}
#     gate_fired = gate_hits = 0
#     random_top1_exp = random_top3_exp = 0.0
#     steps = 0
#
#     for session, seq in test:
#         project = session.project
#         states = [(s, ts) for s, ts in seq]
#         for i in range(len(states) - 1):
#             (current, _), (actual, ts) = states[i], states[i + 1]
#             steps += 1
#
#             probs = model.probabilities(project, current, now=ts)
#             ranked = sorted(probs, key=lambda t: -probs[t])
#             score["markov"]["top1"] += actual == (ranked[0] if ranked else None)
#             score["markov"]["top3"] += actual in ranked[:3]
#             if ranked and probs[ranked[0]] >= GATE_P:
#                 gate_fired += 1
#                 gate_hits += actual in ranked[:3]
#
#             uncond_ranked = [s for s, _ in successor_freq.most_common(3)]
#             score["uncond"]["top1"] += actual == (uncond_ranked[0] if uncond_ranked else None)
#             score["uncond"]["top3"] += actual in uncond_ranked
#
#             previous = states[i - 1][0] if i > 0 else None
#             score["previous"]["top1"] += actual == previous
#
#             if seen_states:
#                 random_top1_exp += 1 / len(seen_states)
#                 random_top3_exp += min(3, len(seen_states)) / len(seen_states)
#
#             # reveal: learn the transition (prequential)
#             store.record_transition(project, current, actual, now=ts)
#             store.record_transition(GLOBAL, current, actual, now=ts)
#             successor_freq[actual] += 1
#             seen_states.update((current, actual))
#         store.increment_session_count(project)
#
#     print(f"{'method':<12} {'top-1':>8} {'top-3':>8}")
#     print("-" * 30)
#     rows = [
#         ("markov", score["markov"]["top1"] / steps, score["markov"]["top3"] / steps),
#         ("uncond", score["uncond"]["top1"] / steps, score["uncond"]["top3"] / steps),
#         ("previous", score["previous"]["top1"] / steps, None),
#         ("random", random_top1_exp / steps, random_top3_exp / steps),
#     ]
#     for name, top1, top3 in rows:
#         top3_s = f"{top3:>7.1%}" if top3 is not None else "      —"
#         print(f"{name:<12} {top1:>7.1%} {top3_s}")
#
#     print(f"\nprefetch gate (p >= {GATE_P}): fired on {gate_fired}/{steps} steps "
#           f"({gate_fired / steps:.1%} of handoffs)")
#     if gate_fired:
#         print(f"hit rate when gated         : {gate_hits / gate_fired:.1%} "
#               f"(top-3 prefetched, state arrived)")
#         print(f"overall prefetch hit rate   : {gate_hits / steps:.1%} of all steps "
#               f"served from cache")
#     print(f"distinct states seen: {len(seen_states)}")
#
#
# if __name__ == "__main__":
#     main()
