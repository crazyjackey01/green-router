"""Adapting RouteLLM's router to this project: from "is the strong model needed?" to
"will the user accept model m's answer?" for every model in the pool.

RouteLLM's BERT router (routellm/bert_gpt4_augmented, XLM-RoBERTa base) was trained on human preference
votes between a strong and a weak model. It answers one question: how likely is the strong model to win.
That is a quality signal only; price enters through a threshold, and energy not at all.

Two ways of reusing it here, both run locally on CPU:

  encode()    keep the router frozen and read out its internal representation of the question
              (mean of the last layer, 768 numbers). A small model on top predicts acceptance per model.
  finetune()  continue training the router itself with one output per model in our pool, on our
              acceptance labels (partial labels allowed).

Energy and price are not predicted by the network: they are known per model and enter in the routing
objective (preference.route). The network supplies the one thing that has to be learned, acceptance.
"""
import hashlib
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, "data", "cache", "routellm_bert")
FEATS = os.path.join(HERE, "data", "cache", "routellm_encoder_feats.npz")
ADAPTED = os.path.join(HERE, "data", "routellm_adapted")
_enc = None


def _key(t):
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


def _load():
    """The RouteLLM router, loaded once and shared with predictors.py (which uses its output probabilities)."""
    global _enc
    if _enc is None:
        import predictors as P
        if P._bert is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            P._bert = (AutoTokenizer.from_pretrained(DIR), AutoModelForSequenceClassification.from_pretrained(DIR).eval())
        _enc = P._bert
    return _enc


def _pool(hidden, mask):
    m = mask.unsqueeze(-1).float()
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1.0)


def encode(texts, batch=16):
    """Frozen RouteLLM router -> [n, 771]: mean-pooled last layer (768) + its three output probabilities.
    Cached on disk when called on a batch (experiments); a single live question is computed and not stored."""
    import torch
    cache = dict(np.load(FEATS)) if os.path.exists(FEATS) else {}
    todo = [t for t in dict.fromkeys(texts) if _key(t) not in cache]
    if todo:
        tok, model = _load()
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            x = tok(chunk, return_tensors="pt", truncation=True, max_length=256, padding=True)
            with torch.no_grad():
                out = model(**x, output_hidden_states=True)
            feats = torch.cat([_pool(out.hidden_states[-1], x["attention_mask"]), torch.softmax(out.logits, -1)], 1).numpy()
            for t, f in zip(chunk, feats):
                cache[_key(t)] = f.astype(np.float32)
        if len(todo) >= 8:
            np.savez(FEATS, **cache)
    return np.array([cache[_key(t)] for t in texts], dtype=float)


class Adapted:
    """RouteLLM's encoder with a new head: one acceptance output per model in the pool."""

    def __init__(self, models):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.models = list(models)
        self.tok = AutoTokenizer.from_pretrained(DIR)
        self.enc = AutoModel.from_pretrained(DIR, add_pooling_layer=False)       # RouteLLM's trained weights
        self.head = torch.nn.Linear(self.enc.config.hidden_size, len(self.models))

    def _logits(self, texts):
        x = self.tok(texts, return_tensors="pt", truncation=True, max_length=192, padding=True)
        return self.head(_pool(self.enc(**x).last_hidden_state, x["attention_mask"]))

    def fit(self, texts, Y, epochs=4, lr=3e-5, head_lr=1e-3, batch=16, freeze_layers=8, seed=0, log=None):
        """Y: per question {model: 0/1}, may be partial; missing labels are masked out of the loss.
        The lower `freeze_layers` layers stay as RouteLLM trained them; the upper layers and the new head learn."""
        import torch
        torch.manual_seed(seed)
        for p in self.enc.embeddings.parameters():
            p.requires_grad = False
        for layer in self.enc.encoder.layer[:freeze_layers]:
            for p in layer.parameters():
                p.requires_grad = False
        T = torch.tensor([[float(y.get(m, 0)) for m in self.models] for y in Y])
        Mk = torch.tensor([[float(m in y) for m in self.models] for y in Y])
        base = (T * Mk).sum(0) / Mk.sum(0).clamp(min=1)                          # start each output at the model's base rate
        with torch.no_grad():
            self.head.bias.copy_(torch.log(base.clamp(0.05, 0.95) / (1 - base.clamp(0.05, 0.95)))); self.head.weight.mul_(0.1)
        opt = torch.optim.AdamW([{"params": [p for p in self.enc.parameters() if p.requires_grad], "lr": lr},
                                 {"params": self.head.parameters(), "lr": head_lr}], weight_decay=0.01)
        n, steps = len(texts), epochs * ((len(texts) + batch - 1) // batch)
        sched = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.05, total_iters=steps)
        rng = np.random.default_rng(seed)
        self.enc.train(); self.head.train()
        for ep in range(epochs):
            order, tot = rng.permutation(n), 0.0
            for i in range(0, n, batch):
                idx = order[i:i + batch]
                loss = (torch.nn.functional.binary_cross_entropy_with_logits(self._logits([texts[j] for j in idx]), T[idx], reduction="none")
                        * Mk[idx]).sum() / Mk[idx].sum().clamp(min=1)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += float(loss) * len(idx)
            if log:
                log(f"  epoch {ep + 1}/{epochs}: loss {tot / n:.3f}")
        self.enc.eval(); self.head.eval()
        return self

    def proba(self, texts, batch=32):
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                out.append(torch.sigmoid(self._logits(texts[i:i + batch])).numpy())
        return np.vstack(out)

    def save(self, path=ADAPTED):
        import json
        import torch
        os.makedirs(path, exist_ok=True)
        torch.save({"enc": self.enc.state_dict(), "head": self.head.state_dict()}, os.path.join(path, "weights.pt"))
        json.dump({"models": self.models}, open(os.path.join(path, "meta.json"), "w"))

    @classmethod
    def load(cls, path=ADAPTED):
        import json
        import torch
        a = cls(json.load(open(os.path.join(path, "meta.json")))["models"])
        w = torch.load(os.path.join(path, "weights.pt"), map_location="cpu")
        a.enc.load_state_dict(w["enc"]); a.head.load_state_dict(w["head"]); a.enc.eval(); a.head.eval()
        return a
