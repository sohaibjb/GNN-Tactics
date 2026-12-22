<p align="center">
  <img src="public/gnn-tactics.png" alt="GNN Tactics logo" width="108" height="108">
</p>

<h1 align="center">GNN Tactics</h1>

<p align="center">
  <strong><a href="https://gnn-tactics.vercel.app/">Live demo</a></strong>
  &nbsp;·&nbsp; <a href="https://gnn-tactics.vercel.app/#playground">Playground</a>
  &nbsp;·&nbsp; <a href="https://gnn-tactics.vercel.app/#replay">Match replay</a>
  &nbsp;·&nbsp; <a href="https://gnn-tactics.vercel.app/#what-if">What if</a>
</p>

## What is GNN Tactics?

GNN Tactics is an interactive football analysis project. It represents players, the ball and both goals as a graph, then uses graph neural networks (GNNs) to study how player positions and movement reveal a team's tactics.

The aim is to answer two football questions.

- **What is the team doing?** Compare a model's reading of an attack with the phase recorded by SkillCorner.
- **How could the team respond?** Move a defender on a simulated pitch and see which tactics gain or lose value against the new shape.

## What you can explore

| Workspace | What you can do | What the result means |
| --- | --- | --- |
| [Playground](https://gnn-tactics.vercel.app/#playground) | Choose formations, drag players or the ball, inspect graph connections and share a scene. | Two models estimate Team A's tactic and rank five responses to Team B's shape using simulated payoffs. |
| [Match replay](https://gnn-tactics.vercel.app/#replay) | Pause a clip, inspect trajectories and switch between six models at the same moment. | **Ground truth** is SkillCorner's recorded phase. **Correct** means the model's highest-ranked phase matches it at that sample. |
| [What if](https://gnn-tactics.vercel.app/#what-if) | Preview how moving a fullback could change the graph. | **Under development.** Editing a copy of a recorded play and comparing predictions are planned features. |

**See where a model gets it wrong.** In Match replay, select **Western United vs Auckland FC · 00:34:42** and choose **GATv2**. At the opening frame, SkillCorner labels the play **Build up**. GATv2 predicts **Chaotic** with 70.8% confidence. Switch models without moving the timeline to compare how they read the same positions.

## Data and methods

### SkillCorner Open Data

The [data loader](gnn_tactics/skillcorner.py) uses [SkillCorner's match files at a pinned revision][skillcorner]. The experiment covers **20 Australian A-League matches from 2024/25**. Each match supplies lineup and pitch metadata, player and ball tracking, and annotated phases of play.

| Training | Validation | Test | Clips in the demo |
| ---: | ---: | ---: | ---: |
| 14 matches | 3 matches | 3 matches | 9 clips, three per test match |

The split keeps each match in one partition. The loader samples 10 Hz tracking at **5 Hz**, scales positions to a 105 × 68 m pitch and orients the team in possession toward the right. It estimates velocity from previous positions and retains SkillCorner's estimates for off-camera players. Missing positions, half-time and lineup changes interrupt a window.

Each two-second window contains ten samples. Its target is the final sample's `team_in_possession_phase_type`, one of **Build up, Chaotic, Create, Direct, Finish, Quick break, Set play** or **Transition**. The task assumes possession and attacking direction are known. An earlier sample in the window can belong to another phase.

### Models in Match replay

All six [phase classifiers](gnn_tactics/phase_models.py) use the same match split and target. Four use the latest frame, including velocity features. Two process the full sequence.

| Model | CLI ID | Input | How it reads the play |
| --- | --- | --- | --- |
| [GATv2][gatv2] | `gatv2` | Latest frame | Learns how much attention to give each neighbor using relative position and distance. |
| Role-aware GNN | `role` | Latest frame | Extends GATv2 with player roles, ordered pairs of roles and whether the two nodes share a team. |
| [EGNN][egnn] | `egnn` | Latest frame | Uses geometric relationships such as distances and the alignment of velocities with relative positions. |
| EGNN + [GRU][gru] | `temporal` | 2 seconds | Encodes each frame with an EGNN and tracks how the team representations change over time. |
| [SEAConv][sea] + [LSTM][lstm] | `sea` | 2 seconds | Combines Fourier position features, edge-aware attention and a recurrent sequence model. |
| D₂ GATv2 | `d2` | Latest frame | Averages graph representations of the original pitch, two axis reflections and a 180° rotation before classification. |

The role-aware encoder is a project-specific extension. The SEAConv-style encoder and D₂ model adapt ideas from [Renner et al.][sea] and [TacticAI][tacticai] to attacking-phase classification.

### Playground and synthetic experiments

The [scene generator](gnn_tactics/data.py) combines four formations with five tactics — possession, counter-attack, high press, wing play and long ball. The Playground uses two separately trained models.

- **EGNN** classifies Team A's tactic from both teams, the ball and both goals, for a total of 25 nodes.
- **EGNN-Q** scores each candidate tactic against Team B, the ball and both goals, for a total of 14 nodes. Each node receives the candidate tactic before message passing. Training uses the simulated outcome of the action played. Evaluation checks whether the highest-scoring action also has the best underlying simulated payoff.

The [research encoders](gnn_tactics/models.py) also include [Deep Sets][deepsets], an edge-free baseline, [GCN][gcn], [GATv2][gatv2] and [EGNN][egnn]. The [experiment runner](experiments/run_all.py) compares graph construction methods and tests how rotations, reflections and translations affect predictions.

## System architecture and logic

**Training** runs locally in Python. NumPy prepares tracking arrays, SciPy builds the spatial graph and PyTorch implements the graph layers and training loops.

**The web app** uses React, TypeScript and Vite. Vercel serves the static build. In Playground, a Web Worker uses Delaunator to rebuild the graph and runs both models after every edit. Match replay reads predictions that Python computed before deployment.

```mermaid
flowchart TB
  subgraph offline["Local training · Python and PyTorch"]
    A["Simulated football scenes"] --> B["Build tactic and payoff graphs"]
    B --> C["Train EGNN and EGNN-Q"]
    D["SkillCorner match tracking"] --> E["Split matches and build windows"]
    E --> F["Train and test six classifiers"]
  end
  subgraph files["Static files · Vercel"]
    C --> G["Model weights in public/models"]
    F --> H["Replay data in public/skillcorner.json"]
  end
  subgraph browser["Browser · React and TypeScript"]
    G --> I["Playground · Edit the pitch"]
    I --> J["Run both models in a Web Worker"]
    J --> K["Tactic probabilities and counter scores"]
    H --> L["Match replay · Select clip and model"]
    L --> M["Read probabilities at the playhead"]
    M --> N["Compare prediction with ground truth"]
  end
  classDef output fill:#dceab2,stroke:#638348,color:#12241a
  class K,N output
```

1. **Build the graph.** [Delaunay triangulation](src/graph.ts) links nearby players and the ball in both directions. The goals connect to every player and the ball, giving the model reference points for depth and distance to goal. A link between players indicates proximity, regardless of whether they exchanged a pass.
2. **Exchange information.** The [PyTorch layers](gnn_tactics/layers.py) aggregate messages from neighbors. The model pools the mean and maximum features separately for each team and for context nodes. A prediction head maps those summaries to class scores or a candidate tactic's payoff.
3. **Update the display.** The [Playground worker](src/analysis.worker.ts) returns the five tactic probabilities and five counter scores to the interface. [Match replay](src/MatchReplay.tsx) interpolates movement between samples and updates probabilities at 5 Hz. Each exported clip stays within one recorded phase.
4. **Add historical context.** The [replay exporter](gnn_tactics/phase_export.py) finds up to 80 similar observations from training matches using the ball and defensive shape. It groups them by phase and shows observed shot rates for groups with at least three examples. Those rates cannot establish what would have happened after a different decision.

## Results and verification

### Match replay · real tracking data

**D₂ GATv2 correctly classified 3,358 of 4,567 test windows (73.53%)** and had the highest macro F1 (64.40%) on this split. The [exported results](public/skillcorner.json) include per-class metrics, confusion matrices, match IDs and the predictions used in the demo.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| **D₂ GATv2** | **73.53%** | **64.32%** | **65.55%** | **64.40%** |
| SEAConv + LSTM | 72.52% | 61.78% | 61.75% | 61.32% |
| EGNN + GRU | 72.19% | 62.52% | 62.47% | 61.76% |
| Role-aware GNN | 71.64% | 61.70% | 62.04% | 61.33% |
| GATv2 | 70.94% | 60.16% | 59.00% | 58.76% |
| EGNN | 68.69% | 59.35% | 58.37% | 58.04% |

The [training pipeline](gnn_tactics/phase_training.py) selects checkpoints by validation macro F1. Test accuracy counts every non-overlapping window equally. Macro scores give each phase equal weight. For example, D₂ GATv2 achieved **81.11% F1** on Build up (728 windows) and **34.15% F1** on Quick break (71 windows).

The nine demo clips show selected examples of Build up, Create and Finish. The table covers all eight phases across the three held-out matches. The percentage next to a replay prediction measures confidence at one instant. The accuracy column measures how often the top prediction was correct across the test set.

#### SkillCorner figures

[View the 17-page report](results/skillcorner/skillcorner-results.pdf) · [Browse all figures](results/skillcorner/README.md) · [Confidence histograms](results/skillcorner/confidence.png) · [Pitch graphs](results/skillcorner/pitch_graphs.png)

![F1 scores for six models across eight phases, with the number of test windows for each phase](results/skillcorner/phase_f1.png)

<details>
<summary><strong>D₂ GATv2 confusion matrix and PCA</strong></summary>

Of the 71 recorded quick breaks, D₂ GATv2 correctly identified 21 and classified 34 as finishes. Each row below represents a recorded phase. Each column represents a prediction.

![D₂ GATv2 confusion matrix with counts and percentages within each recorded phase](results/skillcorner/confusion_d2.png)

Each point in the principal component analysis (PCA) plot represents one test window. The first two components capture **46.8%** of the variance in the 192 features entering the classifier.

![D₂ GATv2 test window representations projected onto the first two principal components and colored by recorded phase](results/skillcorner/pca_d2.png)

</details>

### Playground · synthetic data

| Export | Evaluation target | Held-out scenes | Accuracy |
| --- | --- | ---: | ---: |
| [EGNN](public/models/recognition.json) | Identify Team A's generated tactic | 2,000 | **89.15%** |
| [EGNN-Q](public/models/counter.json) | Choose the highest-payoff simulated response | 2,000 | **83.75%** |

These scores measure performance against the simulator. They cannot establish the effectiveness of a tactical change in a real match.

The [synthetic research results](results/RESULTS.md) come from a separate **two-epoch smoke test** with 100 test scenes per task, as recorded in [the run configuration](results/results.json). The two tables above use the model exports shipped with the app.

### Verification

| Check | What it verifies |
| --- | --- |
| [Graph symmetries](tests/test_symmetries.py) | Player reordering, rigid transformations, coordinate updates and attribution vectors. |
| [SkillCorner pipeline](tests/test_skillcorner.py) | Match isolation, data import, model input shapes, metrics, replay export and checkpoint compatibility. |
| [Browser inference](tests/web.test.ts) | Browser logits and counter scores match [PyTorch fixtures](tests/web_reference.json) within `0.0001`. Also checks formations and shared scenes. |
| [Playback](tests/playback.test.ts) | Interpolation preserves recorded coordinates and keeps trajectories aligned with the current markers. |

**Verification results** · All 22 Python tests and 7 web tests passed. The production build succeeded.

## Run locally

The repository includes the files needed for the demo. With Node.js 24 and npm installed, run the following from the repository root.

```sh
npm ci
npm run dev
```

Open the URL printed by Vite. To run the tests and build the production app, install the Python dependencies in a virtual environment and run these checks.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
npm test
npm run build
```

<details>
<summary><strong>Reproduce the SkillCorner experiments</strong></summary>

The [SkillCorner command](experiments/run_skillcorner.py) downloads the pinned files, prepares the data, trains all six models and exports predictions. Allow several GB of disk space.

```sh
python experiments/run_skillcorner.py run
```

To run individual stages for GATv2 and the role-aware GNN, use the same match list and working directory at each stage. The example keeps its two-model export separate from the demo.

```sh
python experiments/run_skillcorner.py prepare
python experiments/run_skillcorner.py train --models gatv2 role
python experiments/run_skillcorner.py export --models gatv2 role --output .skillcorner/two-models.json
```

- **Existing data.** Use `prepare --offline --data PATH_TO_MATCHES` with one numbered folder per match, containing `{id}_match.json`, `{id}_phases_of_play.csv` and an expanded `{id}_tracking_extrapolated.jsonl`.
- **Training.** Defaults are 20 epochs, batch size 16, hidden width 32, seed 42 and five epochs of early stopping patience. Training uses AdamW and cross-entropy weighted by inverse square root of class frequency. CUDA is selected when available. Use `--device cpu` or reduce `--batch` if needed.
- **Small trial.** Append `--matches 1874553 1886347 1899585 1925299 1927964 --epochs 2 --batch 8 --work .skillcorner/trial --output .skillcorner/trial/replay.json` to the `run` command.
- **Caching.** Raw tracking, prepared windows, checkpoints and detailed metrics stay under `.skillcorner/`. Use `--rebuild` to reparse data and `--retrain` to replace saved checkpoints. Use a new `--work` directory to preserve previous runs.
- **Public export.** By default, `run` and `export` replace `public/skillcorner.json` with the selected models' results. Use `--output` to write elsewhere. Run `python experiments/run_skillcorner.py --help` for all options.

</details>

<details>
<summary><strong>Reproduce the Playground models and research comparisons</strong></summary>

`python experiments/export_web.py` trains the two three-layer Playground models with 32 hidden channels. It replaces both JSON files in `public/models/` and regenerates `tests/web_reference.json`. Run `npm test` afterward to verify browser inference against PyTorch.

`python experiments/run_all.py --quick` runs the synthetic smoke test. Omit `--quick` for the full research comparison, including topology, symmetry and counter-strategy experiments. Both commands write to `results/`.

Vercel builds the site with `npm run build` and serves `dist/`. Run `npm run preview` to inspect the build locally. The browser needs no Python server, database or API key.

</details>

## References

### Data and football research

- **SkillCorner and PySport.** [SkillCorner Open Data][skillcorner] · [Dataset documentation](https://github.com/SkillCorner/opendata/blob/4340d274572876239c154c90bc507a9b3250a656/README.md) · [MIT license](public/skillcorner-license.txt). The project uses revision `4340d27`.
- **Wang et al. (2024).** [TacticAI: an AI assistant for football tactics][tacticai]. *Nature Communications*. Inspiration for the four pitch symmetries.
- **Renner, Koster, Bauer & Schienle (2026).** [Automated Detection of Match Phases in Football from Spatio-Temporal Tracking Data Using Graph Neural Networks][sea]. *arXiv preprint*. Inspiration for the SEAConv-style model.

### Graph and sequence models

- **Zaheer et al. (2017).** [Deep Sets][deepsets]. *NeurIPS*.
- **Kipf & Welling (2017).** [Semi-Supervised Classification with Graph Convolutional Networks][gcn]. *ICLR*.
- **Gilmer et al. (2017).** [Neural Message Passing for Quantum Chemistry](https://proceedings.mlr.press/v70/gilmer17a.html). *ICML*.
- **Veličković et al. (2018).** [Graph Attention Networks](https://arxiv.org/abs/1710.10903). *ICLR*.
- **Brody, Alon & Yahav (2022).** [How Attentive are Graph Attention Networks?][gatv2] *ICLR*. Introduces GATv2.
- **Satorras, Hoogeboom & Welling (2021).** [E(n) Equivariant Graph Neural Networks][egnn]. *ICML*.
- **Bronstein et al. (2021).** [Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges](https://arxiv.org/abs/2104.13478).
- **Cho et al. (2014).** [Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation][gru]. *EMNLP*. Introduces the gated recurrent unit.
- **Hochreiter & Schmidhuber (1997).** [Long Short-Term Memory][lstm]. *Neural Computation*.

[skillcorner]: https://github.com/SkillCorner/opendata/tree/4340d274572876239c154c90bc507a9b3250a656/data/matches
[tacticai]: https://www.nature.com/articles/s41467-024-45965-x
[sea]: https://arxiv.org/abs/2610.11571
[deepsets]: https://arxiv.org/abs/1703.06114
[gcn]: https://arxiv.org/abs/1609.02907
[gatv2]: https://arxiv.org/abs/2105.14491
[egnn]: https://proceedings.mlr.press/v139/satorras21a.html
[gru]: https://aclanthology.org/D14-1179/
[lstm]: https://doi.org/10.1162/neco.1997.9.8.1735
