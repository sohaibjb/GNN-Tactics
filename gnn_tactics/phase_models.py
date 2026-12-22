"""Six football phase classifiers sharing the same SkillCorner input contract."""
from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .layers import GATv2Conv, scatter_sum, segment_softmax
from .models import EGNNEncoder, GATEncoder, team_readout

MODELS = {
    "gatv2": "GATv2",
    "role": "Role-aware GNN",
    "egnn": "EGNN",
    "temporal": "EGNN + GRU",
    "sea": "SEAConv + LSTM",
    "d2": "D₂ GATv2",
}
TEMPORAL = {"sea", "temporal"}


def graph_batch(frames, roles, edges):
    """Convert [batch, time, 23, (x,y,vx,vy)] to disjoint 25-node graphs."""
    device = frames.device
    batch, steps = frames.shape[:2]
    count = batch * steps
    goals = frames.new_tensor([[-52.5, 0, 0, 0], [52.5, 0, 0, 0]])
    points = torch.cat((frames.reshape(count, 23, 4), goals.expand(count, -1, -1)), 1).reshape(-1, 4)
    team = torch.tensor([0] * 11 + [1] * 11 + [2, 0, 1], device=device).repeat(count)
    group = torch.tensor([0] * 11 + [1] * 11 + [2] * 3, device=device).repeat(count)
    types = torch.cat((roles, roles.new_tensor([4, 5, 5]).expand(batch, -1)), 1)
    types = types.repeat_interleave(steps, dim=0).flatten()
    # Type 6 is a player with an unavailable positional assignment.
    features = torch.cat((F.one_hot(team, 3), F.one_hot(types, 7)[:, :6]), 1).float()
    codes = edges.reshape(count, -1).long()
    offsets = torch.arange(count, device=device).unsqueeze(1) * 25
    valid = codes > 0
    src = (codes // 25 + offsets)[valid]
    dst = (codes % 25 + offsets)[valid]
    anchors = torch.arange(23, 25, device=device).repeat_interleave(23)
    players = torch.arange(23, device=device).repeat(2)
    src = torch.cat((src, (offsets + anchors).flatten()))
    dst = torch.cat((dst, (offsets + players).flatten()))
    return SimpleNamespace(
        pos=points[:, :2] / 52.5, vel=points[:, 2:] / 7, h=features, group=group,
        team=team, role=types, num_graphs=count, batch=offsets.flatten().repeat_interleave(25) // 25,
        edge_index=torch.stack((torch.cat((src, dst)), torch.cat((dst, src)))),
    )


class RoleEncoder(nn.Module):
    """Learn a directed relation for each source/target role pair and team relation."""

    def __init__(self, hidden):
        super().__init__()
        self.role = nn.Embedding(7, 8)
        self.relation = nn.Embedding(2 * 7 * 7, 8)
        self.input = nn.Linear(13 + 8, hidden)
        self.layers = nn.ModuleList(GATv2Conv(hidden, hidden, 4, edge_dim=11) for _ in range(2))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in self.layers)

    def forward(self, b):
        src, dst = b.edge_index
        relation = (b.team[src] != b.team[dst]).long() * 49 + 7 * b.role[src] + b.role[dst]
        rel = b.pos[dst] - b.pos[src]
        edge = torch.cat((self.relation(relation), rel, rel.norm(dim=1, keepdim=True)), 1)
        x = self.input(torch.cat((b.h, b.pos, b.vel, self.role(b.role)), 1))
        for layer, norm in zip(self.layers, self.norms):
            x = norm(x + F.silu(layer(x, b.edge_index, edge)))
        return x


class SpatialAttention(nn.Module):
    """SEAConv-style attention. Edge embeddings enter both keys and values."""

    def __init__(self, hidden):
        super().__init__()
        self.query = nn.Linear(hidden, hidden)
        self.key_value = nn.Linear(hidden, hidden)
        self.edge = nn.Linear(4, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x, src, dst, edge):
        width = x.shape[-1] // 4
        q = self.query(x).view(-1, 4, width)
        kv = (self.key_value(x)[src] + self.edge(edge)).view(-1, 4, width)
        score = (q[dst] * kv).sum(-1) / width ** .5
        att = segment_softmax(score, dst, len(x))
        out = scatter_sum(kv * att.unsqueeze(-1), dst, len(x)).reshape_as(x)
        return self.norm(F.silu(out))


class SpatialEncoder(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.input = nn.Linear(13 + 12, hidden)
        self.layers = nn.ModuleList(SpatialAttention(hidden) for _ in range(2))
        self.register_buffer("frequency", torch.pi * torch.tensor([1., 2., 4.]))

    def forward(self, b):
        phase = (b.pos.unsqueeze(-1) * self.frequency).flatten(1)
        x = self.input(torch.cat((b.h, b.pos, b.vel, phase.sin(), phase.cos()), 1))
        loop = torch.arange(len(x), device=x.device)
        src, dst = torch.cat((b.edge_index, loop.expand(2, -1)), 1)
        delta = b.pos[dst] - b.pos[src]
        edge = torch.cat((delta, delta.norm(dim=1, keepdim=True),
                          (b.team[src] == b.team[dst]).float().unsqueeze(1)), 1)
        for layer in self.layers:
            x = layer(x, src, dst, edge)
        return x


class PhaseClassifier(nn.Module):
    def __init__(self, name, n_classes, hidden=32):
        super().__init__()
        if name not in MODELS or hidden % 4:
            raise ValueError("Choose a registered model and a width divisible by four")
        self.name = name
        if name == "role":
            self.encoder = RoleEncoder(hidden)
        elif name == "sea":
            self.encoder = SpatialEncoder(hidden)
        elif name in ("egnn", "temporal"):
            self.encoder = EGNNEncoder(hidden, layers=2)
        else:
            self.encoder = GATEncoder(hidden, layers=2)
        if name in TEMPORAL:
            recurrent = nn.LSTM if name == "sea" else nn.GRU
            self.sequence = recurrent(6 * hidden, hidden, batch_first=True)
        width = hidden if name in TEMPORAL else 6 * hidden
        self.head = nn.Sequential(nn.Linear(width, hidden), nn.SiLU(), nn.Dropout(.15),
                                  nn.Linear(hidden, n_classes))

    def forward(self, frames, roles, edges):
        if self.name not in TEMPORAL:
            frames, edges = frames[:, -1:], edges[:, -1:]
        graph = graph_batch(frames, roles, edges)
        if self.name == "d2":
            # TacticAI-inspired pitch symmetries, including both goal anchors.
            # Average before dropout so all four views share the same head.
            views = []
            for signs in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                scale = frames.new_tensor(signs)
                view = SimpleNamespace(**vars(graph))
                view.pos, view.vel = graph.pos * scale, graph.vel * scale
                views.append(team_readout(self.encoder(view), view))
            return self.head(torch.stack(views).mean(0))
        pooled = team_readout(self.encoder(graph), graph)
        if self.name in TEMPORAL:
            seq, _ = self.sequence(pooled.view(len(frames), frames.shape[1], -1))
            pooled = seq[:, -1]
        return self.head(pooled)
