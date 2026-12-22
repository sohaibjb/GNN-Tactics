<p align="center">
  <img src="public/gnn-tactics.png" alt="GNN Tactics logo" width="88" height="88">
</p>

<h1 align="center">GNN Tactics</h1>

<p align="center">
  Graph neural networks that read football tactics from player positions and movement.
</p>

<p align="center">
  <strong><a href="https://gnn-tactics.vercel.app/">Try the live demo</a></strong>
  &nbsp;·&nbsp; <a href="docs/METHODS.md">Methods</a>
  &nbsp;·&nbsp; <a href="results/skillcorner/skillcorner-results.pdf">17-page results report</a>
</p>

[![Playground: drag players on a pitch and see the predicted tactic and suggested counter](docs/playground.png)](https://gnn-tactics.vercel.app/)

GNN Tactics turns the players, the ball and both goals into a graph, then predicts what the attacking team is doing. The project compares six models on real tracking data from 20 professional matches and includes a web app to explore their predictions.

## Highlights

- **73.5% accuracy across eight phases of play**, tested on 4,567 windows from three matches the models never saw. Always guessing the most common phase scores 37.5%.
- **The symmetry-aware model came out on top.** GATv2 averaged over four reflected and rotated views of the pitch reached 64.4% macro F1, compared with 58.8% for plain GATv2.
- **Models run live in the browser.** The Playground's EGNN inference is written in TypeScript, with no ML library or server. Tests check its outputs against PyTorch.
- **Graph layers written from scratch in PyTorch**, including GATv2 and EGNN. Tests confirm that player order never changes a prediction, and that rotating or reflecting the pitch leaves EGNN's unchanged.

## Explore the demo

| | |
| --- | --- |
| [**Playground**](https://gnn-tactics.vercel.app/#playground) | Drag players and watch the predicted tactic and suggested counter update. Uses models trained on simulated scenes. |
| [**Match replay**](https://gnn-tactics.vercel.app/#replay) | Play real match clips and compare six models with the recorded phase. |
| [**What if**](https://gnn-tactics.vercel.app/#what-if) | Preview of an upcoming tool for editing recorded plays. |

## Results on real matches

| Model | Input | Accuracy | Macro F1 |
| --- | --- | ---: | ---: |
| **D₂ GATv2** (symmetry-aware) | Single frame | **73.5%** | **64.4%** |
| SEAConv + LSTM | 2 seconds | 72.5% | 61.3% |
| EGNN + GRU | 2 seconds | 72.2% | 61.8% |
| Role-aware GNN | Single frame | 71.6% | 61.3% |
| GATv2 | Single frame | 70.9% | 58.8% |
| EGNN | Single frame | 68.7% | 58.0% |

Matches are split 14 / 3 / 3 into training, validation and test, so no match appears in more than one set. Scores come from one training run per model. Rare phases remain difficult: the best model reaches 81% F1 on Build up but 34% on Quick break.

The Playground models score 89.2% on recognizing tactics and 83.8% on choosing the best counter, both on 2,000 simulated scenes. Those scores measure how well they learned the simulator, not real match outcomes.

## Run it locally

```sh
# Web app
npm install
npm run dev

# Download the data, then train and evaluate all six models
pip install -r requirements.txt
python experiments/run_skillcorner.py run

# Tests
npm test
python -m pytest
```

**Built with** PyTorch, NumPy, SciPy, React, TypeScript and Vite.

## Credits

Tracking data comes from [SkillCorner Open Data](https://github.com/SkillCorner/opendata) ([MIT license](public/skillcorner-license.txt)). The symmetry approach is inspired by [TacticAI](https://www.nature.com/articles/s41467-024-45965-x), and the SEAConv-style model by [Renner et al.](https://arxiv.org/abs/2610.11571) See the [full references](docs/METHODS.md#references).
