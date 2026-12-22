# GNN Tactics — Graph Neural Networks & Geometric Deep Learning for Team Strategy

Players are graph nodes. Message passing over their spatial relationships recognises the
strategy a team is playing, and a strategy-conditioned equivariant GNN recommends the
**counter-strategy** that best exploits the opponent's actual shape.

Everything (GCN, GATv2, EGNN, scatter ops, segment softmax, batching) is implemented from
scratch in plain PyTorch, without PyTorch Geometric, to show the mechanics rather than call a library.

## SkillCorner match replay

**Playground** uses the two existing synthetic EGNN models. **Match replay** is a
separate workflow for training and comparing classifiers on recorded football
matches. The app includes exported clips and predictions. Training runs locally.

From the repository folder containing `package.json`, use Python with the
dependencies in `requirements.txt` and Node.js 24. Run these commands once in a
fresh environment.

```powershell
python -m pip install -r requirements.txt
npm ci
```

To download the data, prepare it, train **GATv2 and the role-aware GNN**, evaluate
them and open the app, run the following.

```powershell
python experiments/run_skillcorner.py run --models gatv2 role
npm run dev
```

Open the local URL and select **Match replay**. Choose a clip and a model, play
or scrub the timeline, toggle trajectories and compare the model's prediction
with **Ground truth**, the phase SkillCorner recorded for the entire clip. The
**Correct** or **Incorrect** badge compares the highest-ranked phase at the current
sample with that label. The comparison table below the pitch uses all eligible
test windows, including those outside the replay clips. Playback interpolates
player and ball positions between samples. The probabilities stay on the last
recorded sample until the playhead reaches the next one.

**What if** is a preview under development. The illustration shows a proposed
fullback run. Editing recorded positions and comparing predictions are planned
features. Use `/#what-if` to open the preview or `/#replay` to open Match replay.

To compare **all six** architectures, run the same pipeline without a model filter.
This reuses prepared matches and completed checkpoints for the same dataset.

```powershell
python experiments/run_skillcorner.py run
```

| CLI model ID | Architecture | Input |
|---|---|---|
| `gatv2` | GATv2 with relative position and distance on edges | Latest frame |
| `role` | GATv2 with learned player-role and directed role-pair embeddings, separated by team relationship | Latest frame |
| `egnn` | Equivariant GNN with velocity features | Latest frame |
| `temporal` | EGNN with a GRU over team and context embeddings | 2 seconds |
| `sea` | Fourier positions and SEAConv-style edge attention followed by an LSTM | 2 seconds |
| `d2` | GATv2 averaged over four pitch reflections | Latest frame |

The last two are local adaptations inspired by [SEAConv](https://arxiv.org/abs/2610.11571)
and [TacticAI](https://www.nature.com/articles/s41467-024-45965-x). All six predict
the attacking **phase of play**. The original five synthetic strategy labels and
simulated counter payoffs are separate from the SkillCorner task.

### Data and training options

The downloader uses [SkillCorner Open Data at a pinned revision](https://github.com/SkillCorner/opendata/tree/4340d274572876239c154c90bc507a9b3250a656/data/matches)
and handles Git LFS automatically. That revision has **20 match folders**. Allow
several GB of disk space for raw tracking, prepared windows and checkpoints.
Credit goes to [SkillCorner](https://skillcorner.com/) under the
[included license](public/skillcorner-license.txt).

You can also run each stage separately. Preparation requires no model training.

```powershell
python experiments/run_skillcorner.py prepare
python experiments/run_skillcorner.py train --models gatv2 role
python experiments/run_skillcorner.py export --models gatv2 role
```

- For a small trial, append `--matches 1874553 1886347 1899585 1925299 1927964 --epochs 2 --batch 8 --work .skillcorner/trial` to a `run` command. Use the same match list and work folder for subsequent stages. A trial replaces the replay export unless you pass a different `--output`.
- If you have the data locally, use `prepare --offline --data "D:\opendata\data\matches"`. Each numbered subfolder must contain `{id}_match.json`, `{id}_phases_of_play.csv` and the expanded `{id}_tracking_extrapolated.jsonl`.
- CUDA is selected when available. Try `--batch 4` if GPU memory is tight, or `--device cpu`. Defaults are 20 epochs, batch size 16, hidden width 32 and five epochs of early stopping patience. See `python experiments/run_skillcorner.py --help`.
- Use `--rebuild` to reparse changed local files. Use `--retrain` to replace selected checkpoints, including when changing the seed, width or epoch budget. An interrupted model can have a best-so-far checkpoint. Use `train --models MODEL_ID --retrain` to restart that model, then export all desired models together.
- Files under `.skillcorner/` stay out of Git and Vercel. `checkpoints/<dataset-id>/` contains PyTorch weights and the split manifest. `metrics.json` contains per-class scores, confusion matrices (true labels by row) and aggregate scores.
- Export replaces `public/skillcorner.json` with the requested models' scores and a few recorded clips. This file is public when deployed. It contains team names, shirt numbers, coordinates and precomputed predictions. Raw tracking files and PyTorch weights stay local. Refresh the app after export. To publish the new replay data in the linked Vercel project, run `npm run build` and `vercel deploy --prod`.

### What the results measure

1. The loader aligns 10 Hz tracking with phase intervals, samples every second
   frame, and builds non-overlapping 10-frame windows. It orders players by ID
   within the attacking and defending teams, scales the pitch to 105 by 68 m,
   and makes the team in possession attack to the right. Velocities use backward
   differences. Missing positions, changes of lineup and half-time interrupt a window.
   Off-camera estimates supplied by SkillCorner are retained. Unassigned substitutes
   get a separate unknown role. Delaunay edges connect players and ball, with
   both goals as extra anchors.
2. The label is `team_in_possession_phase_type` at each window's last frame.
   The input assumes possession and attacking direction are known. The prior
   frames can span a phase change. Scores describe this conditional task at the
   sampled instants. Very short phases can be missed.
3. Sorting by match ID gives 14 training, 3 validation and 3 test matches by
   default. The vocabulary and inverse-square-root class weights come from
   training data. A class absent from training raises an error. Validation macro
   F1 chooses checkpoints. Accuracy is per window. Macro precision, recall and
   F1 give equal weight to classes present in the evaluated split.
4. Replays show continuous held-out excerpts with a stable lineup and attacking
   phase. Predictions use a sliding window at 5 Hz. Aggregate scores use the
   original non-overlapping windows. The static app lets you switch models
   without sending tracking data to a prediction server.
5. Historical recommendations compare the clip's first visible frame with
   the first sampled frame of each training phase using ball position, defender
   positions, spread, velocity and distance to the ball. Up to 80 similar
   observations are grouped by phase. The app ranks groups with at least three
   examples by their observed possession-to-shot rate. A possession may span
   several phases. These associations cannot tell us what an unplayed alternative
   would have achieved. No hidden simulated counter labels enter this workflow.

## Interactive playground

[Open the tactics playground](https://gnn-tactics.vercel.app/). Drag a player or the ball,
choose a formation for each team, or generate a new match scene. The recognition panel
classifies Team A. The counter panel ranks Team A's options against Team B. **Share scene**
creates a link containing the positions, velocities and formations in the URL fragment.

The React and TypeScript app runs both trained EGNNs in a browser worker. The Vite build
includes the weights in `public/models/`. It needs no Python service, API keys or database.
Use Node.js 24 and npm from this repository's root.

```sh
npm ci
npm run dev
npm test
npm run build
npm run preview
```

Vercel builds the app with `npm run build` and serves `dist/`. To redeploy from a linked
checkout, run `vercel deploy --prod`. The Python experiments and their outputs stay local.

### Web model training and verification

The web models use three layers with 32 hidden channels and one edge per direction
for each Delaunay side. These are separate training runs from the experiments below.
On 2,000 held-out synthetic scenes per task, the exported classifier reached 89.15%
accuracy and the counter model selected the highest-payoff response in 83.75% of scenes.
The results do not establish performance on real matches.

To retrain both models, install the Python requirements and run
`python experiments/export_web.py`. This replaces the two JSON files in
`public/models/` and the PyTorch reference outputs in `tests/web_reference.json`.
The script uses CUDA when available and otherwise runs on the CPU. Run `npm test`
afterwards to compare the browser implementation with PyTorch and check scene links,
graph sizes and invariance.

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
