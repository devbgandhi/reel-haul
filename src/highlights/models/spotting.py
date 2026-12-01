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
    raise ValueError(f"Unknown model name: {m['name']!r} (supported: 'netvladpp')")
