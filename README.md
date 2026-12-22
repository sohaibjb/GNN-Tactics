<p align="center">
  <img src="public/gnn-tactics.png" alt="GNN Tactics logo" width="88" height="88">
</p>

<h1 align="center">GNN Tactics</h1>

<p align="center">
  Graph neural networks that read football tactics from player positions and movement.
</p>

<p align="center">
  <strong><a href="https://gnn-tactics.vercel.app/">Try the live demo</a></strong>
  &nbsp;·&nbsp; <a href="#data">Data</a>
  &nbsp;·&nbsp; <a href="#results">Results</a>
  &nbsp;·&nbsp; <a href="results/skillcorner/skillcorner-results.pdf">17-page results report</a>
</p>

<p align="center">
  <a href="https://github.com/sohaibjb/GNN-Tactics/actions/workflows/tests.yml"><img src="https://github.com/sohaibjb/GNN-Tactics/actions/workflows/tests.yml/badge.svg" alt="Test status"></a>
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

## Data

### Real matches: SkillCorner Open Data

Match replay uses **[SkillCorner Open Data](https://github.com/SkillCorner/opendata)**, released with PySport under the MIT license. It covers **20 Australian A-League matches from the 2024/25 season**, pinned to [one revision](https://github.com/SkillCorner/opendata/tree/4340d274572876239c154c90bc507a9b3250a656/data/matches) so results can be reproduced.

| In the dataset | Amount | Used here |
| --- | ---: | --- |
| Tracking frames: positions of all players and the ball, 10 per second | 1,244,814 | Yes, sampled at 5 per second |
| Phases of play: labeled start and end of each attacking phase | 8,834 | Yes, as the labels to predict |
| Match files: lineups, player roles and pitch size | 20 | Yes |
| Dynamic events: possessions, passing options, off-ball runs and pressing actions | 94,361 | No |

Positions of off-camera players are SkillCorner estimates. The tracking becomes **31,352 two-second windows**, each labeled with the phase at its last frame:

| Create | Finish | Build up | Chaotic | Set play | Direct | Transition | Quick break |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12,234 | 7,045 | 4,987 | 3,049 | 1,318 | 1,118 | 1,102 | 499 |

Whole matches are kept together: 14 for training (22,288 windows), 3 for validation (4,497) and 3 for testing (4,567).

### Simulated scenes: Playground

A recording shows only the tactic a team chose, never how the alternatives would have gone. The Playground models therefore learn from [generated scenes](gnn_tactics/data.py), where every option can be scored. Each scene is one frozen moment containing:

- **22 players, the ball and both goals.** Players have a position, velocity and role (goalkeeper, defender, midfielder or forward).
- **One of five tactics per team:** possession, counter-attack, high press, wing play or long ball.
- **One of four formations per team:** 4-4-2, 4-3-3, 3-5-2 or 4-2-3-1.
- **Random variation** in team shape, player positions, speed and ball location, so no two scenes are alike.
- **A score for each of the five possible responses**, based on the opponent's defensive line height, width, gap between lines, spread and pressing, plus how the two tactics match up.

| Task | Training | Validation | Test |
| --- | ---: | ---: | ---: |
| Recognize Team A's tactic | 6,000 | 1,000 | 2,000 |
| Choose the best response to Team B | 10,000 | 1,000 | 2,000 |

## Results

### Match replay: real matches

| Model | Sees | How it reads the play | Accuracy | Macro F1 |
| --- | --- | --- | ---: | ---: |
| **D₂ GATv2** | 1 frame | GATv2 averaged over four reflected and rotated pitches | **73.5%** | **64.4%** |
| SEAConv + LSTM | 2 seconds | Attention over positions and distances, then a sequence model | 72.5% | 61.3% |
| EGNN + GRU | 2 seconds | EGNN on each frame, then a sequence model | 72.2% | 61.8% |
| Role-aware GNN | 1 frame | GATv2 with player roles and team relationships | 71.6% | 61.3% |
| GATv2 | 1 frame | Learns which neighbors deserve attention | 70.9% | 58.8% |
| EGNN | 1 frame | Uses distances and directions of movement | 68.7% | 58.0% |

Accuracy counts every window equally, while macro F1 counts every phase equally. Scores come from one training run per model. Rare phases remain difficult: the best model reaches 81% F1 on Build up but 34% on Quick break.

### Playground: simulated scenes

These are the two models running in the live app, each tested on 2,000 new scenes:

| Model | Task | Accuracy |
| --- | --- | ---: |
| **EGNN** | Recognize Team A's tactic | **89.15%** |
| **EGNN-Q** | Choose the highest-scoring response to Team B | **83.75%** |

With five options per task, random guessing would score about 20%. These scores show how well the models learned the simulator, not whether a tactic would work in a real match.

### Full results report

**Want to check the results in detail? [Open the 17-page PDF report](results/skillcorner/skillcorner-results.pdf).** It covers the six Match replay models, with F1 for every phase, confusion matrices, confidence charts and learned features. You can also [browse the figures](results/skillcorner/README.md).

## Run it locally

You need Node.js 22.12 or later for the web app, and Python for the models.

```sh
git clone https://github.com/sohaibjb/GNN-Tactics.git
cd GNN-Tactics

# Web app
npm install
npm run dev

# Python tests
pip install -r requirements.txt
python -m pytest
```

To download the match data (about 1.8 GB) and retrain all six Match replay models, run `python experiments/run_skillcorner.py run`.

**Built with** PyTorch, NumPy, SciPy, React, TypeScript and Vite.

## Credits

Tracking data comes from [SkillCorner Open Data](https://github.com/SkillCorner/opendata) ([MIT license](public/skillcorner-license.txt)). The symmetry approach is inspired by [TacticAI](https://www.nature.com/articles/s41467-024-45965-x), and the SEAConv-style model by [Renner et al.](https://arxiv.org/abs/2610.11571)

## License

The code is available under the [MIT License](LICENSE). The match data and fonts keep their own licenses: [SkillCorner](public/skillcorner-license.txt) and [Funnel](public/funnel-license.txt).
