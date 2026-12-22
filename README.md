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
| [Playground](https://gnn-tactics.vercel.app/#playground) | Choose formations, drag players or the ball, inspect graph connections and share a scene. | Models estimate Team A's tactic and rank five responses to Team B's shape using simulated payoffs. |
| [Match replay](https://gnn-tactics.vercel.app/#replay) | Pause a clip, inspect trajectories and switch between six models at the same moment. | **Ground truth** is SkillCorner's recorded phase. **Correct** means the model's highest-ranked phase matches it at that sample. |
| [What if](https://gnn-tactics.vercel.app/#what-if) | Preview how moving a fullback could change the graph. | **Under development.** Editing a copy of a recorded play and comparing predictions are planned features. |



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

The SEAConv-style encoder and D₂ model adapt ideas from [Renner et al.][sea] and [TacticAI][tacticai] to attacking-phase classification.

### Playground and synthetic experiments

**Playground runs [two models](experiments/export_web.py)** on each edited scene. **EGNN** identifies Team A's tactic and **EGNN-Q** ranks five responses to Team B's shape. The [six models in Match replay](#models-in-match-replay) classify the attacking phase in recorded SkillCorner matches.

The [scene generator](gnn_tactics/data.py) combines four formations with five tactics — possession, counter-attack, high press, wing play and long ball.

The [synthetic experiments](experiments/run_all.py) compared **four model families across nine configurations**. Five configurations identify the tactic being played and four recommend a response to the opponent's shape.

| [Model family](gnn_tactics/models.py) | Tactic recognition | Counter-strategy |
| --- | --- | --- |
| [Deep Sets][deepsets] · baseline without graph edges | DeepSets | DeepSets-Q |
| [GCN][gcn] · graph convolution | GCN | GCN-Q |
| [GATv2][gatv2] · graph attention | GATv2 and GATv2 with geometric augmentation | GATv2-Q |
| [EGNN][egnn] · equivariant graph neural network | EGNN | EGNN-Q |

#### Why use synthetic data?

A match recording shows what happened after a team chose a long ball. It cannot show what would have happened if the same team had played down the wing at that moment. The simulator scores all five options against the same defensive shape, so we can check whether the model picks the highest-scoring response. We can also repeat a scene after rotating or reflecting the pitch to test whether predictions stay consistent.

These scores measure how well the models learn the simulator's rules. Whether a recommendation improves real match outcomes remains an open question. The separate SkillCorner experiments use real tracking data to evaluate attacking-phase recognition.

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

The training pipeline selects checkpoints by validation macro F1. Test accuracy counts every non-overlapping window equally. Macro scores give each phase equal weight. For example, D₂ GATv2 achieved **81.11% F1** on Build up (728 windows) and **34.15% F1** on Quick break (71 windows).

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

These scores measure performance against the simulator. They are different in establishing the effectiveness of a tactical change in a real match.

The [synthetic research results](results/RESULTS.md) come from a separate **two-epoch smoke test** with 100 test scenes per task, as recorded in [the run configuration](results/results.json). The two tables above use the model exports shipped with the app.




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
