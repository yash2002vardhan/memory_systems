"""Optional learned predictor for the prefetch arm — a small full-history GRU.

Drop-in alternative to NGramPredictor for workloads that are BOTH long-horizon AND
high-entropy with long-range dependencies (e.g. embodied/web agents like ALFWorld,
where it beat the n-gram by ~7 pts top-3). For SHORT (ToolBench, avg len 3) or
LOW-ENTROPY (coding-agent activity states) workloads the counting n-gram is already
optimal and far cheaper — use this only when the domain warrants it.

Same surface as NGramPredictor: `.fit(chains)` then `.predict_prefix(prefix, k)`.
torch is imported lazily, so importing this module costs nothing until `fit`.
"""

from __future__ import annotations

UNK = "<unk>"


class GRUPredictor:
    def __init__(self, dim: int = 64, hidden: int = 128, epochs: int = 40,
                 max_prefix: int = 64, lr: float = 1e-3, seed: int = 0):
        self.dim, self.hidden, self.epochs = dim, hidden, epochs
        self.max_prefix, self.lr, self.seed = max_prefix, lr, seed
        self.vocab: list[str] = []
        self._sid: dict[str, int] = {}
        self._model = None

    def fit(self, chains: list[list[str]]) -> "GRUPredictor":
        import torch
        import torch.nn as nn

        self.vocab = [UNK] + sorted({s for seq in chains for s in seq})
        self._sid = {s: i for i, s in enumerate(self.vocab)}
        V = len(self.vocab)

        class _Net(nn.Module):
            def __init__(self, v, d, h):
                super().__init__()
                self.emb = nn.Embedding(v, d)
                self.gru = nn.GRU(d, h, batch_first=True)
                self.out = nn.Linear(h, v)

            def forward(self, x):
                return self.out(self.gru(self.emb(x))[0])

        torch.manual_seed(self.seed)
        net = _Net(V, self.dim, self.hidden)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()
        seqs = [[self._enc(s) for s in seq] for seq in chains if len(seq) >= 2]

        net.train()
        for _ in range(self.epochs):
            for s in seqs:                              # teacher-forced next-state
                x, y = torch.tensor([s[:-1]]), torch.tensor(s[1:])
                opt.zero_grad()
                loss_fn(net(x)[0], y).backward()
                opt.step()
        net.eval()
        self._model = net
        return self

    def _enc(self, s: str) -> int:
        return self._sid.get(s, self._sid[UNK])

    def predict_prefix(self, prefix: list[str], k: int = 3) -> list[str]:
        """Top-k next states given the FULL prefix (the GRU's advantage)."""
        import torch
        if self._model is None or not prefix:
            return []
        ids = [self._enc(s) for s in prefix[-self.max_prefix:]]
        with torch.no_grad():
            logits = self._model(torch.tensor([ids]))[0, -1]
            top = torch.topk(logits, min(k, len(self.vocab))).indices.tolist()
        return [self.vocab[i] for i in top]
