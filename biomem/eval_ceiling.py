"""Predictability-ceiling probe for the prefetch arm — is the wall the model or the data?

Trains a real sequence model (a GRU, the honest stand-in for an SSM) and asks whether it
beats the last-1/2-state n-gram at predicting the next agent action. The first run said
"data-bound" — but on ToolBench, whose chains average 3 steps. This version runs on
LONG-horizon trajectories (SWE-smith ~27, OpenHands ~60, ALFWorld ~20-50 steps), where the
GRU predicts from the FULL prefix, so any long-range structure can actually be used.

Metric mirrors the prefetch eval: for each test position i>0, predict the next state from
its prefix; score top-1 / top-3, overall AND on the *new-state* slice (cur != next) —
retention/self-loops are already trivial, so new-state@3 is the headroom number.

Verdict:
  GRU ~= n-gram on new-state@3  -> data-bound: a sequence model / SSM does not help here.
  GRU  >> n-gram                -> long-range headroom (then a CHEAP recurrent model, not Mamba).

Usage: python -m biomem.eval_ceiling --dataset {toolbench,swe,openhands,alfworld}
                                      --granularity G [--epochs 40 --max-prefix 64]
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from biomem.transitions_ngram import NGramPredictor

UNK = "<unk>"


# ---------- dataset -> state sequences -------------------------------------------------

def _swe_oh_fine(step) -> str:
    tool = step["tool"].lower()
    cmd = (step.get("cmd") or "").strip()
    head = cmd.split()[0] if cmd.split() else ""
    if "bash" in tool:
        return f"bash:{head.split('/')[-1]}" if head else "bash"
    if "editor" in tool or "str_replace" in tool:
        return f"edit:{head}" if head else "edit"
    return tool                                   # think / submit / finish / browse


def _swe_oh_sequences(raw_trajs, granularity):
    from v9.datasets import swe_step_state
    out = []
    for t in raw_trajs:
        steps = t.get("steps") or []
        if granularity == "coarse":
            seq = [swe_step_state(s["tool"], s.get("cmd") or "") or "other" for s in steps]
        else:                                     # fine
            seq = [_swe_oh_fine(s) for s in steps]
        if len(seq) >= 2:
            out.append(seq)
    return out


def load_sequences(dataset: str, granularity: str) -> list[list[str]]:
    if dataset == "toolbench":
        from biomem.toolbench import load_chains
        return load_chains(10 ** 9, granularity)        # api | tool
    if dataset == "alfworld":
        from biomem.alfworld import load_chains
        return load_chains(10 ** 9, granularity)        # verb | action
    if dataset == "swe":
        from v9.datasets import _swe_load_raw
        tr, te = _swe_load_raw()
        return _swe_oh_sequences(tr + te, granularity)  # coarse | fine
    if dataset == "openhands":
        from v9.datasets import oh_load_split
        tr, te = oh_load_split()
        return _swe_oh_sequences(tr + te, granularity)
    sys.exit(f"unknown dataset {dataset}")


# ---------- top-1/top-3 scoring over the prefix ----------------------------------------

def _score(predict, test, k=3):
    """predict(prefix) -> ranked next states. Returns
    (overall@1, overall@3, new@1, new@3, n_all, n_new)."""
    o1 = o3 = n1 = n3 = n_all = n_new = 0
    for seq in test:
        for i in range(1, len(seq)):
            prefix, cur, true = seq[:i], seq[i - 1], seq[i]
            ranked = predict(prefix)
            hit1, hit3 = (ranked[:1] == [true]), (true in ranked[:k])
            o1 += hit1; o3 += hit3; n_all += 1
            if cur != true:                       # new-state slice (not retention)
                n1 += hit1; n3 += hit3; n_new += 1
    return (o1 / max(n_all, 1), o3 / max(n_all, 1),
            n1 / max(n_new, 1), n3 / max(n_new, 1), n_all, n_new)


# ---------- GRU sequence model (full-prefix; torch) ------------------------------------

def _gru_predictor(train, vocab, epochs, max_prefix, k=3):
    import torch
    import torch.nn as nn

    sid = {s: i for i, s in enumerate(vocab)}
    V, unk = len(vocab), sid[UNK]
    enc = lambda s: sid.get(s, unk)

    class GRU(nn.Module):
        def __init__(self, v, d=64, h=128):
            super().__init__()
            self.emb = nn.Embedding(v, d)
            self.gru = nn.GRU(d, h, batch_first=True)
            self.out = nn.Linear(h, v)

        def forward(self, x):                      # [B,T] -> [B,T,V]
            return self.out(self.gru(self.emb(x))[0])

    torch.manual_seed(0)
    model = GRU(V)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    seqs = [[enc(s) for s in seq] for seq in train if len(seq) >= 2]

    model.train()
    for ep in range(epochs):
        tot = 0.0
        for s in seqs:                             # teacher-forced full-sequence next-state
            x, y = torch.tensor([s[:-1]]), torch.tensor(s[1:])
            opt.zero_grad()
            loss = loss_fn(model(x)[0], y)
            loss.backward(); opt.step()
            tot += loss.item()
        if ep == 0 or ep == epochs - 1:
            print(f"    gru epoch {ep + 1}/{epochs} loss {tot / max(len(seqs), 1):.3f}")

    model.eval()

    def predict(prefix):
        ids = [enc(s) for s in prefix[-max_prefix:]]   # FULL (capped) prefix
        with torch.no_grad():
            logits = model(torch.tensor([ids]))[0, -1]
            topk = torch.topk(logits, min(k, V)).indices.tolist()
        return [vocab[i] for i in topk]

    return predict


# ---------- main -----------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=("toolbench", "swe", "openhands", "alfworld"),
                   default="swe")
    p.add_argument("--granularity", default="fine",
                   help="toolbench: api|tool  swe/openhands: coarse|fine  alfworld: verb|action")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--max-prefix", type=int, default=64)
    a = p.parse_args()

    chains = load_sequences(a.dataset, a.granularity)
    if not chains:
        sys.exit("no sequences loaded")
    split = int(len(chains) * 0.7)
    train, test = chains[:split], chains[split:]
    avg_len = statistics.mean(len(c) for c in chains)
    vocab = [UNK] + sorted({s for seq in train for s in seq})
    print(f"ceiling probe | {a.dataset}/{a.granularity} | {len(chains)} seqs | "
          f"avg len {avg_len:.1f} | vocab {len(vocab)} | train {len(train)} test {len(test)}")

    ng1 = NGramPredictor(order=1).fit(train)
    ng2 = NGramPredictor(order=2).fit(train)
    models = {
        "ngram-1": lambda pfx: ng1.predict(None, pfx[-1]),
        "ngram-2": lambda pfx: ng2.predict(pfx[-2] if len(pfx) >= 2 else None, pfx[-1]),
    }
    try:
        import torch  # noqa: F401
        print("  training full-prefix GRU probe...")
        models["gru"] = _gru_predictor(train, vocab, a.epochs, a.max_prefix)
    except ImportError:
        print("  (torch missing -> skipping GRU; pip install torch)")

    print(f"\n{'model':>10}{'overall@1':>11}{'overall@3':>11}{'newstate@1':>12}{'newstate@3':>12}")
    res = {}
    for name, fn in models.items():
        o1, o3, n1, n3, n_all, n_new = _score(fn, test)
        res[name] = n3
        print(f"{name:>10}{o1:>10.1%}{o3:>11.1%}{n1:>12.1%}{n3:>12.1%}")
    print(f"\n(scored over {n_all} handoffs, {n_new} of them new-state)")

    if "gru" in res:
        base = max(res["ngram-1"], res["ngram-2"])
        lift = res["gru"] - base
        verdict = ("DATA-BOUND: full-history model does not beat the n-gram — SSM not worth it."
                   if lift < 0.03 else
                   "HEADROOM: long-range context helps -> try a CHEAP recurrent predictor (not Mamba).")
        print(f"\nGRU new-state@3 vs best n-gram: {res['gru']:.1%} vs {base:.1%} "
              f"({lift:+.1%}) -> {verdict}")


if __name__ == "__main__":
    main()
