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

GNN Tactics uses graph neural networks to read football tactics from the positions of players, the ball and both goals.

- **Playground** — Move players or the ball to see how the predicted tactic and suggested responses change.
- **Match replay** — Compare six models’ predictions with SkillCorner’s recorded attacking phase across nine clips.
- **What if** — Editing a recorded play to compare predictions is under development.

## How it works

Python and PyTorch train the models. The React app runs [Playground models](src/analysis.worker.ts) in the browser and loads [precomputed predictions](public/skillcorner.json) for replays.

For the [six replay models](gnn_tactics/phase_models.py), we split 20 A-League matches from [SkillCorner Open Data][skillcorner] into 14 for training, three for validation and three for testing. The Role-aware GNN extends GATv2 with player roles and team relationships.

## Results

### Match replay

![F1 scores for six models across eight attacking phases on the three test matches](results/skillcorner/phase_f1.png)

The full Match replay results are in the [PDF report](results/skillcorner/skillcorner-results.pdf).

### Playground

We [trained both models](experiments/export_web.py) on [simulated scenes](gnn_tactics/data.py) spanning four formations and five tactics. Each was tested on 2,000 unseen simulated scenes.

| Model and task | Training data | Test accuracy |
| --- | --- | ---: |
| [EGNN](public/models/recognition.json) identifies Team A’s tactic | 6,000 labeled scenes | 89.15% |
| [EGNN-Q](public/models/counter.json) selects the highest-scoring response | 10,000 opponent shapes paired with a response and its simulated payoff | 83.75% |

[Browse the Playground graphs](results/figures/). They show a [separate two-epoch experiment](results/results.json) with 100 test scenes per task.

## References

- **Football** · [SkillCorner Open Data][skillcorner] · [License](public/skillcorner-license.txt) · [TacticAI][tacticai] · [Match phase detection][sea]
- **Graph and set models** · [Deep Sets][deepsets] · [GCN][gcn] · [Message passing](https://proceedings.mlr.press/v70/gilmer17a.html) · [GAT](https://arxiv.org/abs/1710.10903) · [GATv2][gatv2] · [EGNN][egnn] · [Geometric deep learning](https://arxiv.org/abs/2104.13478)
- **Sequence models** · [GRU][gru] · [LSTM][lstm]

[skillcorner]: https://github.com/SkillCorner/opendata/tree/4340d274572876239c154c90bc507a9b3250a656/data/matches
[tacticai]: https://www.nature.com/articles/s41467-024-45965-x
[sea]: https://arxiv.org/abs/2610.11571
[deepsets]: https://arxiv.org/abs/1703.06114
[gcn]: https://arxiv.org/abs/1609.02907
[gatv2]: https://arxiv.org/abs/2105.14491
[egnn]: https://proceedings.mlr.press/v139/satorras21a.html
[gru]: https://aclanthology.org/D14-1179/
[lstm]: https://doi.org/10.1162/neco.1997.9.8.1735
