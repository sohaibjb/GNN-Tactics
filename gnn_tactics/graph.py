"""
Scene -> graph conversion, batching, and E(2) transforms.

Node set: players (+ ball) + both goals.
  * Geometric attributes (transform under E(2)):  pos (N,2), vel (N,2)
  * Invariant attributes (do not transform):      h = [team one-hot | type one-hot]

Why goals are nodes: a fully E(2)-invariant model has no notion of "forward"
or "wide". Putting the goals in the graph anchors the reference frame *inside*
the data, so line height, width etc. become relative (invariant) quantities.
The model stays coordinate-system agnostic but still understands the pitch.

Topology: Delaunay triangulation over players + ball (a natural model of
passing lanes / spatial adjacency), plus goal nodes linked to everything.
Delaunay is equivariant under similarity transforms, so the *edge set* does
not change when the scene is rotated, reflected or translated.

Batching follows the PyG convention: graphs are concatenated into one big
disconnected graph, edge indices are offset, and a `batch` vector maps each
node to its graph.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial import Delaunay

from .data import GOAL_A, GOAL_B, HALF_L, Scene

POS_SCALE = HALF_L   # metres -> roughly [-1, 1]
VEL_SCALE = 7.0      # m/s   -> roughly [-1, 1]
TEAM_A, TEAM_B, NEUTRAL = 0, 1, 2
T_GK, T_DEF, T_MID, T_FWD, T_BALL, T_GOAL = range(6)
N_NODE_FEAT = 3 + 6
GROUP_A, GROUP_B, GROUP_CTX = 0, 1, 2  # readout groups


@dataclass
class Graph:
    pos: torch.Tensor          # (N, 2)  geometric
    vel: torch.Tensor          # (N, 2)  geometric
    h: torch.Tensor            # (N, F)  invariant
    edge_index: torch.Tensor   # (2, E)  row 0 = source j, row 1 = target i
    group: torch.Tensor        # (N,)    0 team A, 1 team B, 2 context
    node_type: torch.Tensor    # (N,)
    y: torch.Tensor            # graph label (strategy id)
    extra: dict = field(default_factory=dict)

    @property
    def num_nodes(self):
        return self.pos.shape[0]


def _edges(pos: np.ndarray, connect_idx: np.ndarray, goal_idx: np.ndarray, mode: str, k: int) -> np.ndarray:
    pts = pos[connect_idx]
    n = len(connect_idx)
    E = set()
    if mode == "delaunay":
        for simplex in Delaunay(pts).simplices:
            for a in range(3):
                for b in range(a + 1, 3):
                    E.add((simplex[a], simplex[b]))
    elif mode == "knn":
        D = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
        np.fill_diagonal(D, np.inf)
        for i in range(n):
            for j in np.argsort(D[i])[:k]:
                E.add((min(i, j), max(i, j)))
    elif mode == "complete":
        E = {(i, j) for i in range(n) for j in range(i + 1, n)}
    else:
        raise ValueError(mode)
    pairs = [(connect_idx[a], connect_idx[b]) for a, b in E]
    pairs += [(g, c) for g in goal_idx for c in connect_idx]
    src = [a for a, b in pairs] + [b for a, b in pairs]
    dst = [b for a, b in pairs] + [a for a, b in pairs]
    return np.array([src, dst], dtype=np.int64)


def scene_to_graph(scene: Scene, teams=("A", "B"), mode: str = "delaunay", k: int = 6) -> Graph:
    """teams=("A","B") for strategy recognition; ("B",) for counter-strategy (opponent only)."""
    pos, vel, team, ntype = [], [], [], []
    if "A" in teams:
        pos.append(scene.posA); vel.append(scene.velA)
        team += [TEAM_A] * 11; ntype += list(scene.rolesA)
    if "B" in teams:
        pos.append(scene.posB); vel.append(scene.velB)
        team += [TEAM_B] * 11; ntype += list(scene.rolesB)
    pos.append(scene.ball[None]); vel.append(np.zeros((1, 2)))
    team.append(NEUTRAL); ntype.append(T_BALL)
    pos.append(np.stack([GOAL_A, GOAL_B])); vel.append(np.zeros((2, 2)))
    team += [TEAM_A, TEAM_B]; ntype += [T_GOAL, T_GOAL]

    pos, vel = np.concatenate(pos), np.concatenate(vel)
    team, ntype = np.array(team), np.array(ntype)
    n = len(pos)
    goal_idx = np.arange(n - 2, n)
    connect_idx = np.arange(n - 2)
    ei = _edges(pos, connect_idx, goal_idx, mode, k)

    h = np.zeros((n, N_NODE_FEAT), dtype=np.float32)
    h[np.arange(n), team] = 1.0
    h[np.arange(n), 3 + ntype] = 1.0
    group = np.where(ntype >= T_BALL, GROUP_CTX, team)

    return Graph(
        pos=torch.tensor(pos / POS_SCALE, dtype=torch.float32),
        vel=torch.tensor(vel / VEL_SCALE, dtype=torch.float32),
        h=torch.tensor(h),
        edge_index=torch.tensor(ei),
        group=torch.tensor(group, dtype=torch.long),
        node_type=torch.tensor(ntype, dtype=torch.long),
        y=torch.tensor(scene.s_A, dtype=torch.long),
        extra=dict(
            s_A=torch.tensor(scene.s_A), s_B=torch.tensor(scene.s_B),
            payoff=torch.tensor(scene.payoff, dtype=torch.float32),
            outcome=torch.tensor(scene.outcome, dtype=torch.float32),
        ),
    )


def collate(graphs: list[Graph]) -> SimpleNamespace:
    offsets = np.cumsum([0] + [g.num_nodes for g in graphs[:-1]])
    return SimpleNamespace(
        pos=torch.cat([g.pos for g in graphs]),
        vel=torch.cat([g.vel for g in graphs]),
        h=torch.cat([g.h for g in graphs]),
        edge_index=torch.cat([g.edge_index + int(o) for g, o in zip(graphs, offsets)], dim=1),
        group=torch.cat([g.group for g in graphs]),
        node_type=torch.cat([g.node_type for g in graphs]),
        batch=torch.cat([torch.full((g.num_nodes,), i, dtype=torch.long) for i, g in enumerate(graphs)]),
        y=torch.stack([g.y for g in graphs]),
        extra={k: torch.stack([g.extra[k] for g in graphs]) for k in graphs[0].extra},
        num_graphs=len(graphs),
    )


# ------------------------------------------------------------------ E(2) group actions
def rotation(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def random_orthogonal(rng) -> np.ndarray:
    R = rotation(rng.uniform(0, 2 * np.pi))
    return R @ np.diag([1.0, -1.0]) if rng.random() < 0.5 else R


NAMED_TRANSFORMS = {
    "canonical": lambda rng: (np.eye(2), np.zeros(2)),
    "half_time_flip": lambda rng: (-np.eye(2), np.zeros(2)),            # attack direction swapped
    "mirror": lambda rng: (np.diag([1.0, -1.0]), np.zeros(2)),         # left/right flank swapped
    "random_E2": lambda rng: (random_orthogonal(rng), rng.uniform(-0.6, 0.6, size=2)),  # any tracking frame
}


def transform_graph(g: Graph, R: np.ndarray, t: np.ndarray) -> Graph:
    """Apply x -> R x + t, v -> R v. Edge set is unchanged (Delaunay/kNN are E(2)-equivariant)."""
    Rt = torch.tensor(R, dtype=torch.float32)
    return replace(g, pos=g.pos @ Rt.T + torch.tensor(t, dtype=torch.float32), vel=g.vel @ Rt.T)


def transform_dataset(graphs, name: str, seed: int = 0):
    rng = np.random.default_rng(seed)
    return [transform_graph(g, *NAMED_TRANSFORMS[name](rng)) for g in graphs]


def random_e2_batch(batch, gen: torch.Generator):
    """On-the-fly data augmentation: an independent random E(2) element per graph."""
    B = batch.num_graphs
    th = torch.rand(B, generator=gen) * 2 * np.pi
    c, s = torch.cos(th), torch.sin(th)
    R = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)  # (B,2,2)
    flip = (torch.rand(B, generator=gen) < 0.5).float() * -2 + 1
    R = R * torch.stack([torch.ones(B), flip], -1)[:, None, :]
    t = (torch.rand(B, 2, generator=gen) - 0.5) * 1.2
    Rn = R[batch.batch]
    out = SimpleNamespace(**vars(batch))
    out.pos = torch.einsum("nij,nj->ni", Rn, batch.pos) + t[batch.batch]
    out.vel = torch.einsum("nij,nj->ni", Rn, batch.vel)
    return out
