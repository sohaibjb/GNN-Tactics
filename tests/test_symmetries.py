"""
Symmetry tests. Geometric deep learning makes *testable* promises:

  1. Permutation invariance   (all GNNs): relabelling players doesn't change the output.
  2. E(2) invariance          (EGNN): rotating/reflecting/translating the pitch doesn't change the output.
  3. E(2) equivariance        (EGNN): updated coordinates and coordinate gradients transform with the input.
  4. Graph topology equivariance: Delaunay edges are unchanged by rigid motions.
  5. A coordinate-feature GAT is *not* invariant (sanity check that the test can fail).
"""
import numpy as np
import pytest
import torch

from gnn_tactics.data import generate_scenes
from gnn_tactics.explain import coordinate_attribution
from gnn_tactics.graph import _edges, collate, random_orthogonal, scene_to_graph, transform_graph
from gnn_tactics.layers import scatter_sum, segment_softmax
from gnn_tactics.models import CounterQNet, StrategyClassifier

torch.manual_seed(0)
RNG = np.random.default_rng(0)
SCENES = generate_scenes(8, seed=99)
GRAPHS = [scene_to_graph(s) for s in SCENES]
OPP_GRAPHS = [scene_to_graph(s, teams=("B",)) for s in SCENES]


def random_E2():
    return random_orthogonal(RNG), RNG.uniform(-0.6, 0.6, size=2)


def permute(g, perm):
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(len(perm))
    return type(g)(pos=g.pos[perm], vel=g.vel[perm], h=g.h[perm], edge_index=inv[g.edge_index],
                   group=g.group[perm], node_type=g.node_type[perm], y=g.y, extra=g.extra)


@pytest.mark.parametrize("enc", ["deepsets", "gcn", "gatv2", "egnn"])
def test_permutation_invariance(enc):
    m = StrategyClassifier(enc).eval()
    g = GRAPHS[0]
    perm = torch.randperm(g.num_nodes)
    with torch.no_grad():
        a, b = m(collate([g])), m(collate([permute(g, perm)]))
    assert torch.allclose(a, b, atol=1e-5)


def test_egnn_classifier_E2_invariant():
    m = StrategyClassifier("egnn").eval()
    with torch.no_grad():
        base = m(collate(GRAPHS))
        for _ in range(5):
            R, t = random_E2()
            moved = m(collate([transform_graph(g, R, t) for g in GRAPHS]))
            assert torch.allclose(base, moved, atol=1e-4), (base - moved).abs().max()


def test_egnn_qnet_E2_invariant():
    m = CounterQNet("egnn").eval()
    with torch.no_grad():
        base = m.q_all(collate(OPP_GRAPHS))
        R, t = random_E2()
        moved = m.q_all(collate([transform_graph(g, R, t) for g in OPP_GRAPHS]))
    assert torch.allclose(base, moved, atol=1e-4)


def test_egnn_coordinates_E2_equivariant():
    m = StrategyClassifier("egnn").eval()
    R, t = random_E2()
    b = collate(GRAPHS)
    bm = collate([transform_graph(g, R, t) for g in GRAPHS])
    with torch.no_grad():
        _, x = m.encoder(b, return_coords=True)
        _, xm = m.encoder(bm, return_coords=True)
    Rt = torch.tensor(R, dtype=torch.float32)
    expected = x @ Rt.T + torch.tensor(t, dtype=torch.float32)
    assert torch.allclose(xm, expected, atol=1e-4)


def test_attribution_vectors_E2_equivariant():
    """Explanations inherit the symmetry: gradient arrows rotate with the pitch (no translation part)."""
    m = CounterQNet("egnn")
    g = OPP_GRAPHS[0]
    R, t = random_E2()
    _, grad = coordinate_attribution(m, g, 2)
    _, grad_m = coordinate_attribution(m, transform_graph(g, R, t), 2)
    assert torch.allclose(grad_m, grad @ torch.tensor(R, dtype=torch.float32).T, atol=1e-4)


def test_delaunay_edges_invariant_under_rigid_motion():
    s = SCENES[0]
    pos = np.concatenate([s.posA, s.posB, s.ball[None], [[-52.5, 0], [52.5, 0]]])
    n = len(pos)
    R, t = random_E2()
    e1 = _edges(pos, np.arange(n - 2), np.arange(n - 2, n), "delaunay", 6)
    e2 = _edges(pos @ R.T + t * 50, np.arange(n - 2), np.arange(n - 2, n), "delaunay", 6)
    assert set(map(tuple, e1.T)) == set(map(tuple, e2.T))


def test_coordinate_feature_gat_is_not_invariant():
    m = StrategyClassifier("gatv2").eval()
    R = np.array([[0.0, -1.0], [1.0, 0.0]])
    with torch.no_grad():
        a = m(collate(GRAPHS))
        b = m(collate([transform_graph(g, R, np.zeros(2)) for g in GRAPHS]))
    assert not torch.allclose(a, b, atol=1e-3)


def test_segment_softmax_normalises_per_target():
    idx = torch.tensor([0, 0, 1, 1, 1, 3])
    p = segment_softmax(torch.randn(6, 2), idx, 4)
    sums = scatter_sum(p, idx, 4)
    assert torch.allclose(sums[[0, 1, 3]], torch.ones(3, 2), atol=1e-6)
    assert torch.allclose(sums[2], torch.zeros(2))
