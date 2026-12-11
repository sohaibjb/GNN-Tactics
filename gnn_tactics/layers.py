"""
Message-passing layers implemented from scratch in plain PyTorch.

Convention: edge_index[0] = source j, edge_index[1] = target i; messages flow
j -> i and are aggregated at i with a permutation-invariant operator.

  GCNConv    Kipf & Welling (2017)       spectral-motivated, symmetric normalisation
  GATv2Conv  Brody et al. (2022)         dynamic attention (fixes GAT's static ranking)
  EGNNLayer  Satorras et al. (2021)      E(n)-equivariant message passing
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------- scatter primitives
def scatter_sum(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = src.new_zeros((dim_size,) + src.shape[1:])
    return out.index_add_(0, index, src)


def scatter_mean(src, index, dim_size):
    total = scatter_sum(src, index, dim_size)
    count = scatter_sum(torch.ones_like(index, dtype=src.dtype), index, dim_size).clamp(min=1)
    return total / count.view(-1, *[1] * (src.dim() - 1))


def scatter_max(src, index, dim_size):
    out = src.new_full((dim_size,) + src.shape[1:], float("-inf"))
    idx = index.view(-1, *[1] * (src.dim() - 1)).expand_as(src)
    out = out.scatter_reduce(0, idx, src, reduce="amax", include_self=True)
    return torch.where(torch.isinf(out), torch.zeros_like(out), out)  # empty segments -> 0


def segment_softmax(scores, index, num_segments):
    """Softmax over all edges that share the same target node."""
    seg_max = scatter_max(scores.detach(), index, num_segments)
    e = (scores - seg_max[index]).exp()
    return e / (scatter_sum(e, index, num_segments)[index] + 1e-16)


def mlp(din, dhid, dout, act=nn.SiLU, last_act=False):
    layers = [nn.Linear(din, dhid), act(), nn.Linear(dhid, dout)]
    if last_act:
        layers.append(act())
    return nn.Sequential(*layers)


# ----------------------------------------------------------------- GCN
class GCNConv(nn.Module):
    """H' = D^{-1/2} (A + I) D^{-1/2} H W"""

    def __init__(self, din, dout):
        super().__init__()
        self.lin = nn.Linear(din, dout, bias=False)
        self.bias = nn.Parameter(torch.zeros(dout))

    def forward(self, x, edge_index):
        N = x.size(0)
        loop = torch.arange(N, device=x.device)
        src = torch.cat([edge_index[0], loop])
        dst = torch.cat([edge_index[1], loop])
        deg = scatter_sum(torch.ones_like(dst, dtype=x.dtype), dst, N)
        norm = deg[src].rsqrt() * deg[dst].rsqrt()
        xw = self.lin(x)
        return scatter_sum(xw[src] * norm[:, None], dst, N) + self.bias


# ----------------------------------------------------------------- GATv2
class GATv2Conv(nn.Module):
    """
    e_ij = a^T LeakyReLU(W_s h_j + W_t h_i + W_e e_ij);  alpha_ij = softmax_j(e_ij)
    h_i' = ||_heads  sum_j alpha_ij W_s h_j
    """

    def __init__(self, din, dout, heads=4, edge_dim=None):
        super().__init__()
        assert dout % heads == 0
        self.H, self.D = heads, dout // heads
        self.W_src = nn.Linear(din, dout)
        self.W_dst = nn.Linear(din, dout)
        self.W_edge = nn.Linear(edge_dim, dout, bias=False) if edge_dim else None
        self.att = nn.Parameter(torch.empty(heads, self.D))
        nn.init.xavier_uniform_(self.att)

    def forward(self, x, edge_index, edge_attr=None, return_attention=False):
        N = x.size(0)
        loop = torch.arange(N, device=x.device)
        src = torch.cat([edge_index[0], loop])
        dst = torch.cat([edge_index[1], loop])
        xs = self.W_src(x).view(N, self.H, self.D)
        xd = self.W_dst(x).view(N, self.H, self.D)
        z = xs[src] + xd[dst]
        if self.W_edge is not None:
            ea = torch.cat([edge_attr, edge_attr.new_zeros(N, edge_attr.size(1))])
            z = z + self.W_edge(ea).view(-1, self.H, self.D)
        score = (F.leaky_relu(z, 0.2) * self.att).sum(-1)             # (E, H)
        alpha = segment_softmax(score, dst, N)                        # (E, H)
        out = scatter_sum(xs[src] * alpha[..., None], dst, N).reshape(N, -1)
        return (out, (torch.stack([src, dst]), alpha)) if return_attention else out


# ----------------------------------------------------------------- EGNN
class EGNNLayer(nn.Module):
    """
    E(2)-equivariant layer (Satorras, Hoogeboom & Welling, 2021), extended with
    velocity-aware invariants. Every quantity entering an MLP is a scalar that is
    invariant to rotations, reflections and translations:

        s_ij = [ |x_i - x_j|^2,  <v_i, x_j - x_i>,  <v_j, x_i - x_j>,  <v_i, v_j>,  |v_i|,  |v_j| ]
        m_ij = phi_e(h_i, h_j, s_ij) * sigmoid(phi_inf(.))       (soft edge gating)
        x_i' = x_i + mean_j (x_i - x_j)/(|x_i - x_j| + 1) * phi_x(m_ij)   (equivariant)
        h_i' = LayerNorm(h_i + phi_h(h_i, sum_j m_ij))                   (invariant)

    <v_i, x_j - x_i> means "is player i running towards player j?" which is how
    pressing, overlapping runs and breaks become visible to an invariant model.
    """

    N_EDGE_SCALARS = 6

    def __init__(self, hdim, update_coords=True):
        super().__init__()
        self.update_coords = update_coords
        self.phi_e = mlp(2 * hdim + self.N_EDGE_SCALARS, hdim, hdim, last_act=True)
        self.phi_inf = nn.Linear(hdim, 1)
        self.phi_h = mlp(2 * hdim, hdim, hdim)
        self.norm = nn.LayerNorm(hdim)
        if update_coords:
            self.phi_x = mlp(hdim, hdim, 1)
            nn.init.xavier_uniform_(self.phi_x[-1].weight, gain=1e-3)

    @staticmethod
    def edge_scalars(pos, vel, src, dst):
        rel = pos[dst] - pos[src]                                  # x_i - x_j
        d2 = (rel ** 2).sum(-1, keepdim=True)
        vi_towards_j = (vel[dst] * -rel).sum(-1, keepdim=True)
        vj_towards_i = (vel[src] * rel).sum(-1, keepdim=True)
        vi_dot_vj = (vel[dst] * vel[src]).sum(-1, keepdim=True)
        vi_n = vel[dst].norm(dim=-1, keepdim=True)
        vj_n = vel[src].norm(dim=-1, keepdim=True)
        return rel, d2, torch.cat([d2, vi_towards_j, vj_towards_i, vi_dot_vj, vi_n, vj_n], -1)

    def forward(self, h, pos, vel, edge_index):
        src, dst = edge_index
        N = h.size(0)
        rel, d2, s = self.edge_scalars(pos, vel, src, dst)
        m = self.phi_e(torch.cat([h[dst], h[src], s], -1))
        gate = torch.sigmoid(self.phi_inf(m))
        m = m * gate
        if self.update_coords:
            direction = rel / (d2.sqrt() + 1.0)
            pos = pos + scatter_mean(direction * self.phi_x(m), dst, N)
        h = self.norm(h + self.phi_h(torch.cat([h, scatter_sum(m, dst, N)], -1)))
        return h, pos, gate
