"""Action-spotting model: NetVLAD++ (Giancola & Ghanem, 2021), the official SoccerNet baseline.

Plain-English version
---------------------
Input: a 15 s window = 30 feature rows × 512 numbers, centred on some moment, e.g. 34:12.
Question: "for each of the 17 classes, did that event happen at the centre (34:12)?"
Output: 17 logits. ``sigmoid(logit)`` is a probability between 0 and 1.

How it answers:
1. **Split the window in two:** the 15 rows *before* the centre and the 15 *after*.
   This is the "++" in NetVLAD++. Order matters in soccer: before a goal you see an
   attack and a shot, after it you see a celebration and a replay. Pooling the halves
   separately keeps that before/after information. A single pool would mix it together.
2. **NetVLAD pooling on each half:** turn a variable number of rows into one fixed-size
   vector (see ``NetVLAD`` below).
3. **Concatenate both halves → dropout → linear layer → 17 logits.**

Each class gets its own sigmoid instead of one softmax across the 17, because
two events can share a moment (a goal and a kick-off restart, a foul and a yellow
card), so the classes aren't mutually exclusive.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


class NetVLAD(nn.Module):
    """Pool a set of T feature vectors into one vector by "residuals to learned clusters".

    Intuition: the model learns K cluster centres, which you can think of as "visual words"
    such as *crowd close-up*, *goalmouth*, *wide midfield shot*. For each frame it computes
    a soft assignment to each cluster, then sums the frame's difference (residual) from
    that cluster's centre. The result records *which* kinds of frames appeared and
    *how they differ* from the typical one. That's much richer than averaging the frames,
    which blurs everything together.

    Shapes: (B, T, D) -> (B, K * D)
    """

    def __init__(self, num_clusters: int, dim: int) -> None:
        super().__init__()
        self.num_clusters = num_clusters
        self.dim = dim
        self.assign = nn.Linear(dim, num_clusters)  # soft-assignment scores per frame
        self.centroids = nn.Parameter(torch.randn(num_clusters, dim) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, K): how strongly each frame belongs to each cluster
        a = F.softmax(self.assign(x), dim=-1)
        # Σ_t a[t,k] * (x[t] - c[k])  ==  Σ_t a[t,k] x[t]  -  c[k] Σ_t a[t,k]
        weighted_sum = torch.einsum("btk,btd->bkd", a, x)  # (B, K, D)
        vlad = weighted_sum - a.sum(dim=1).unsqueeze(-1) * self.centroids  # (B, K, D)
        vlad = F.normalize(vlad, dim=-1)  # intra-normalisation: no single cluster dominates
        return F.normalize(vlad.flatten(1), dim=-1)  # (B, K*D), unit length


class NetVLADPlusPlus(nn.Module):
    """Before/after NetVLAD pooling + linear classifier. (B, T, D) -> (B, num_classes) logits."""

    def __init__(
        self,
        input_dim: int = 512,
        num_classes: int = 17,
        vocab_size: int = 64,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        clusters_per_side = vocab_size // 2
        self.pool_before = NetVLAD(clusters_per_side, input_dim)
        self.pool_after = NetVLAD(clusters_per_side, input_dim)
        # Randomly zeroes features during training so the model can't rely on any single one.
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(2 * clusters_per_side * input_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mid = x.shape[1] // 2
        pooled = torch.cat([self.pool_before(x[:, :mid]), self.pool_after(x[:, mid:])], dim=1)
        return self.head(self.dropout(pooled))


class TemporalTransformer(nn.Module):
    """Small transformer encoder over the window. (B, T, D) -> (B, num_classes) logits.

    How it differs from NetVLAD++: NetVLAD++ pools frames as an *unordered* bag on each
    side of the centre, so it knows "there was a celebration after the centre" but not
    whether it came 1 s or 7 s after. Self-attention with position embeddings lets every
    frame look at every other frame *and* know where it sits in time, e.g. "ball near the
    goal at -2 s, then players running together at +3 s, then a replay at +10 s". That
    ordering is useful for longer windows (e.g. 30 s), where NetVLAD++'s two bags get
    blurry.

    The cost: more parameters and less inductive bias, so it can overfit 300 training
    games. That's why it's an option to compare on validation mAP, not the default.

    Readout: the centre frame's output token (the question is "what happens at the
    centre?") concatenated with the mean over all tokens (overall context).
    """

    def __init__(
        self,
        input_dim: int = 512,
        num_classes: int = 17,
        window_frames: int = 30,
        d_model: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        # One learned vector per position in the window: tells the model "this frame is
        # 3 s before the centre" (attention by itself is order-blind).
        self.pos = nn.Parameter(torch.zeros(1, window_frames, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, num_heads, dim_feedforward=2 * d_model, dropout=dropout,
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(2 * d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x) + self.pos[:, : x.shape[1]]
        h = self.norm(self.encoder(h))
        centre = h[:, x.shape[1] // 2]
        return self.head(self.dropout(torch.cat([centre, h.mean(dim=1)], dim=-1)))


def build_model(cfg: dict[str, Any], num_classes: int = 17) -> nn.Module:
    """Create the model named in ``cfg["model"]["name"]``."""
    m = cfg["model"]
    if m["name"] == "netvladpp":
        return NetVLADPlusPlus(
            input_dim=cfg["features"]["dim"],
            num_classes=num_classes,
            vocab_size=m["vocab_size"],
            dropout=m.get("dropout", 0.4),
        )
    if m["name"] == "transformer":
        t = m.get("transformer", {})
        return TemporalTransformer(
            input_dim=cfg["features"]["dim"],
            num_classes=num_classes,
            window_frames=int(round(m["window_seconds"] * cfg["features"]["fps"])),
            d_model=t.get("d_model", 256),
            num_layers=t.get("num_layers", 2),
            num_heads=t.get("num_heads", 4),
            dropout=t.get("dropout", 0.2),
        )
    raise ValueError(f"Unknown model name: {m['name']!r} (supported: 'netvladpp', 'transformer')")
