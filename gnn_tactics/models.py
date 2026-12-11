"""
Encoders (node embeddings), a team-aware readout, and the two task heads.

  DeepSets  : no edges at all. Permutation-invariant but ignores relations.
  GCN       : relational, isotropic aggregation, raw coordinates as features.
  GATv2     : relational, anisotropic attention, relative displacements as edge features.
  EGNN      : relational and E(2)-equivariant by construction.

Non-equivariant encoders see coordinates as ordinary input features, which is
what most applied work does. The EGNN keeps coordinates separate and only ever
consumes invariant scalars.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .data import N_STRAT
from .graph import N_NODE_FEAT
from .layers import EGNNLayer, GATv2Conv, GCNConv, mlp, scatter_max, scatter_mean

N_GROUPS = 3


class DeepSetsEncoder(nn.Module):
    equivariant = False

    def __init__(self, hidden=64, layers=3, cond_dim=0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_NODE_FEAT + 4 + cond_dim, hidden), nn.SiLU(),
                                 *[m for _ in range(layers - 1) for m in (nn.Linear(hidden, hidden), nn.SiLU())])

    def forward(self, b, cond=None):
        x = torch.cat([b.h, b.pos, b.vel] + ([cond] if cond is not None else []), -1)
        return self.net(x)


class GCNEncoder(nn.Module):
    equivariant = False

    def __init__(self, hidden=64, layers=3, cond_dim=0):
        super().__init__()
        self.inp = nn.Linear(N_NODE_FEAT + 4 + cond_dim, hidden)
        self.convs = nn.ModuleList([GCNConv(hidden, hidden) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])

    def forward(self, b, cond=None):
        x = self.inp(torch.cat([b.h, b.pos, b.vel] + ([cond] if cond is not None else []), -1))
        for conv, norm in zip(self.convs, self.norms):
            x = norm(x + torch.relu(conv(x, b.edge_index)))
        return x


class GATEncoder(nn.Module):
    equivariant = False

    def __init__(self, hidden=64, layers=3, heads=4, cond_dim=0):
        super().__init__()
        self.inp = nn.Linear(N_NODE_FEAT + 4 + cond_dim, hidden)
        self.convs = nn.ModuleList([GATv2Conv(hidden, hidden, heads, edge_dim=3) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])

    def forward(self, b, cond=None, return_attention=False):
        x = self.inp(torch.cat([b.h, b.pos, b.vel] + ([cond] if cond is not None else []), -1))
        src, dst = b.edge_index
        rel = b.pos[dst] - b.pos[src]
        ea = torch.cat([rel, rel.norm(dim=-1, keepdim=True)], -1)
        atts = []
        for conv, norm in zip(self.convs, self.norms):
            out = conv(x, b.edge_index, ea, return_attention=return_attention)
            if return_attention:
                out, a = out
                atts.append(a)
            x = norm(x + torch.relu(out))
        return (x, atts) if return_attention else x


class EGNNEncoder(nn.Module):
    equivariant = True

    def __init__(self, hidden=64, layers=3, cond_dim=0, update_coords=True):
        super().__init__()
        self.inp = nn.Linear(N_NODE_FEAT + cond_dim, hidden)  # invariant features only
        self.layers = nn.ModuleList([EGNNLayer(hidden, update_coords) for _ in range(layers)])

    def forward(self, b, cond=None, return_coords=False):
        h = self.inp(torch.cat([b.h] + ([cond] if cond is not None else []), -1))
        pos = b.pos
        for layer in self.layers:
            h, pos, _ = layer(h, pos, b.vel, b.edge_index)
        return (h, pos) if return_coords else h


ENCODERS = {"deepsets": DeepSetsEncoder, "gcn": GCNEncoder, "gatv2": GATEncoder, "egnn": EGNNEncoder}


def team_readout(H, b):
    """Mean + max pooling separately over team A, team B and context nodes."""
    seg = b.batch * N_GROUPS + b.group
    n = b.num_graphs * N_GROUPS
    mean = scatter_mean(H, seg, n).view(b.num_graphs, -1)
    mx = scatter_max(H, seg, n).view(b.num_graphs, -1)
    return torch.cat([mean, mx], -1)


class StrategyClassifier(nn.Module):
    """Graph-level classification: which strategy is team A playing?"""

    def __init__(self, encoder: str, hidden=64, **kw):
        super().__init__()
        self.encoder = ENCODERS[encoder](hidden=hidden, **kw)
        self.head = nn.Sequential(nn.Linear(2 * N_GROUPS * hidden, hidden), nn.SiLU(),
                                  nn.Dropout(0.1), nn.Linear(hidden, N_STRAT))

    def embed(self, b):
        return team_readout(self.encoder(b), b)

    def forward(self, b):
        return self.head(self.embed(b))


class CounterQNet(nn.Module):
    """
    Q(s, G_opp): expected outcome of playing strategy s against the opponent
    shape G_opp. The strategy embedding is injected into every node *before*
    message passing (strategy-conditioned message passing), so the network can
    look for different weaknesses depending on the plan it is evaluating.
    Trained offline from logged (opponent shape, strategy played, outcome)
    tuples, i.e. a contextual bandit with a uniform logging policy.
    """

    def __init__(self, encoder: str, hidden=64, strat_dim=16, **kw):
        super().__init__()
        self.strat_emb = nn.Embedding(N_STRAT, strat_dim)
        self.encoder = ENCODERS[encoder](hidden=hidden, cond_dim=strat_dim, **kw)
        self.head = mlp(2 * N_GROUPS * hidden + strat_dim, hidden, 1)

    def forward(self, b, s):
        e = self.strat_emb(s)
        H = self.encoder(b, cond=e[b.batch])
        return self.head(torch.cat([team_readout(H, b), e], -1)).squeeze(-1)

    def q_all(self, b):
        return torch.stack([self(b, torch.full((b.num_graphs,), k, dtype=torch.long))
                            for k in range(N_STRAT)], -1)

    def recommend(self, b):
        return self.q_all(b).argmax(-1)
