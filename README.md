# GNN Tactics — Graph Neural Networks & Geometric Deep Learning for Team Strategy

Players are graph nodes. Message passing over their spatial relationships recognises the
strategy a team is playing, and a strategy-conditioned equivariant GNN recommends the
**counter-strategy** that best exploits the opponent's actual shape.

Everything (GCN, GATv2, EGNN, scatter ops, segment softmax, batching) is implemented from
scratch in plain PyTorch, without PyTorch Geometric, to show the mechanics rather than call a library.

![Strategy gallery](results/figures/01_strategy_gallery.png)

## Why geometric deep learning fits this problem

Team sport has three symmetries, and each one dictates an architectural choice.

**1. Players are an unordered set → permutation-invariant message passing.**
There is no canonical "player 7". Any model that flattens 22 coordinates into a vector
must learn the same tactic 22! times over. GNNs aggregate messages with permutation-invariant
operators (sum, mean, max, softmax-weighted sum), so relabelling players provably
does not change the output (`tests/test_symmetries.py::test_permutation_invariance`).

**2. Tactics don't depend on the coordinate frame → E(2) equivariance.**
Tracking providers use different origins and axes; teams swap ends at half-time; a press on
the left flank is the same idea as one on the right. Rotations, reflections and translations
of the pitch form the group E(2). The EGNN here (Satorras et al., 2021) only feeds
*invariant scalars* into its MLPs, like squared distances and velocity inner products
`⟨v_i, x_j − x_i⟩` ("is player i running at player j?"), and updates coordinates only along
relative vectors `x_i − x_j`. Invariance is therefore guaranteed by construction rather than
learned from augmented data.

**3. But "forward" still matters → anchor the frame inside the graph.**
A fully invariant model can't tell a high line from a deep block, because "high" is a
direction. The fix is to put both **goals into the graph as nodes**. Line height, width and
depth become distances and angles *relative to the goals*, which are invariant. The model
is frame-agnostic yet pitch-aware. This is the same idea as including reference atoms in
molecular graphs.

**Topology choice respects the symmetry too.** Edges come from a Delaunay triangulation
(a natural model of passing lanes and spatial adjacency). Delaunay is equivariant under
similarity transforms, so the edge set itself never changes when the pitch is rotated (tested).

## Tasks

| Task | Input graph | Output | Level |
|---|---|---|---|
| Strategy recognition | both teams + ball + goals (25 nodes) | which of 5 strategies team A plays | graph classification |
| Counter-strategy | opponent + ball + goals (14 nodes) | Q(s, opponent) for each of our 5 strategies | strategy-conditioned graph regression |

Strategies: **possession, counter-attack, high press, wing play, long ball**. Each is generated on
top of a randomly chosen formation (4-4-2, 4-3-3, 3-5-2, 4-2-3-1), so formation is a nuisance
variable. The model must learn the collective shape of a plan, not slot positions.

**Counter-strategy ground truth** depends on the opponent's continuous geometry: defensive line
height (space in behind), width (exposed flanks), gap between lines, overall spread, and
pressing intensity measured from velocities toward the ball. Each of our strategies exploits a
different weakness. Two opponents with the *same* strategy label can therefore need *different*
counters, which is the hypothesis Experiment 3 tests.

The Q-network is trained **offline** from logged `(opponent shape, strategy we played, noisy outcome)`
tuples (a contextual bandit with a uniform logging policy). Model selection uses only observed
outcomes; hidden payoffs are used for evaluation only.

## Architecture

```
node invariants h (team, role)  ─┐
strategy embedding e_s (Q-net) ──┼─► Linear ─► [EGNN layer] × 3 ─► team-wise mean+max readout ─► MLP
coordinates x, velocities v ─────┘        │                         (team A | team B | context)
                                          └─ messages m_ij = φ_e(h_i, h_j, ‖x_i−x_j‖², ⟨v_i,x_j−x_i⟩, ⟨v_j,x_i−x_j⟩, ⟨v_i,v_j⟩, ‖v_i‖, ‖v_j‖)
                                             gated by σ(φ_inf(m_ij)),  x_i ← x_i + mean_j (x_i−x_j)/(‖·‖+1)·φ_x(m_ij)
```

- **Strategy-conditioned message passing**: in the Q-network the strategy embedding is
  injected into every node *before* message passing, so the network looks for different
  weaknesses depending on the plan it's evaluating, instead of just concatenating at the end.
- **Team-aware readout**: separate mean+max pooling over team A, team B and context nodes keeps
  "who is where" information that a single global pool would blur.
- **Baselines**: DeepSets (permutation-invariant, no edges: tests whether *relations* matter),
  GCN (isotropic aggregation), GATv2 (dynamic attention with relative-displacement edge features,
  the typical applied choice), and GATv2 trained with random E(2) augmentation (the "learn the
  symmetry from data" alternative).

## Results

Results from the full run (single CPU core). Run `python experiments/run_all.py` to regenerate every number and figure, including the counter-strategy table.

![Robustness](results/figures/02_recognition_robustness.png)

### 1. Strategy recognition (5 classes, 2,000 test scenes)

| Model | Params | Canonical | Half-time flip | Mirror | Random E(2) |
|---|---:|---:|---:|---:|---:|
| DeepSets | 34,181 | 0.882 | 0.146 | 0.884 | 0.264 |
| GCN | 38,725 | 0.882 | 0.201 | 0.882 | 0.258 |
| GATv2 | 51,973 | 0.885 | 0.125 | 0.891 | 0.245 |
| GATv2 + E(2) augmentation | 51,973 | 0.894 | 0.887 | 0.888 | 0.893 |
| **EGNN (ours)** | 65,147 | **0.885** | **0.885** | **0.885** | **0.885** |

Models that read raw coordinates collapse toward chance when the frame changes. The EGNN's
accuracy is identical under every transform, by construction. Augmented GATv2 reaches similar
accuracy but only approximately, and only after learning the symmetry from data. The EGNN's
advantage here is guaranteed invariance without augmentation, not higher accuracy. "Mirror"
barely hurts any model because the generator is left-right symmetric, so mirrored scenes are
close to in-distribution.

### 2. Graph construction ablation (EGNN, 3,000 training scenes, 20 epochs)

| Topology | Edges / graph | Test acc. |
|---|---:|---:|
| Delaunay | 246 | 0.838 |
| kNN (k=6) | 269 | 0.848 |

### 3. Counter-strategy recommendation (partial; finish by running the script)

| Method | Best-response acc. | Mean regret | Acc. under random E(2) |
|---|---:|---:|---:|
| DeepSets-Q | 0.825 | 0.052 | 0.387 |
| GCN-Q | 0.809 | 0.063 | 0.354 |

In a smaller pilot, a label oracle that knows the opponent's true strategy reached only about 0.53
best-response accuracy, so reading the opponent's geometry clearly beats reading their label.


## Repository layout

```
gnn_tactics/
  data.py      synthetic scene generator, formations, strategies, geometric payoff model
  graph.py     scene → graph (Delaunay / kNN / complete), batching, E(2) group actions
  layers.py    scatter ops, segment softmax, GCNConv, GATv2Conv, EGNNLayer (from scratch)
  models.py    encoders, team-wise readout, StrategyClassifier, CounterQNet
  train.py     training loops, metrics (accuracy, best-response accuracy, regret)
  explain.py   coordinate-gradient attributions (equivariant explanations)
  viz.py       pitch drawing and result figures
experiments/run_all.py   reproduces every number and figure in this README
tests/test_symmetries.py permutation / E(2) invariance & equivariance tests
results/                 RESULTS.md, results.json, figures/
```

## Reproduce

```bash
pip install -r requirements.txt
pytest -q                               # 11 symmetry tests, ~3 s
python experiments/run_all.py --quick   # smoke test, ~1 min
python experiments/run_all.py           # full run, ~45 min on a single CPU core
```

## Limitations and next steps

- **Synthetic data.** Strategies and payoffs are hand-designed, so the absolute numbers say
  more about the generator than about football. The pipeline is built to swap in real
  tracking data: open sources such as Metrica Sports sample games or StatsBomb 360 freeze
  frames map directly onto `Scene` (positions, velocities from frame differences, ball).
- **Snapshots, not sequences.** Tactics unfold over time. A natural extension is a temporal GNN
  (an EGNN encoder per frame followed by a GRU or transformer over time) or a
  spatio-temporal graph with edges across frames.
- **Counter-strategy is a one-step bandit.** A fuller treatment would model the opponent's
  adaptation (a two-player game with best-response dynamics), or use off-policy evaluation
  for non-uniform logging policies as in real match data.
- **Heterogeneous relations.** Teammate and opponent edges currently share weights,
  distinguished only through node features. Relation-specific message functions (R-GCN /
  heterogeneous GNN) are a straightforward next step.
- **Higher-order geometry.** EGNN uses scalarised (type-0) messages. Steerable or Clifford
  group-equivariant networks would let directional features (like body orientation) pass
  through layers as vectors.

## References

- Kipf & Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017
- Veličković et al., *Graph Attention Networks*, ICLR 2018; Brody et al., *How Attentive are Graph Attention Networks?* (GATv2), ICLR 2022
- Zaheer et al., *Deep Sets*, NeurIPS 2017
- Satorras, Hoogeboom & Welling, *E(n) Equivariant Graph Neural Networks*, ICML 2021
- Bronstein, Bruna, Cohen & Veličković, *Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges*, 2021
- Wang et al., *TacticAI: an AI assistant for football tactics*, Nature Communications 2024 (geometric deep learning on corner kicks; inspiration for the symmetry framing)
