# Results

## 1. Strategy recognition (5 classes, test accuracy)

| Model | Params | Canonical | Half-time flip | Mirror | Random E(2) |
|---|---:|---:|---:|---:|---:|
| DeepSets | 34,181 | 0.200 | 0.200 | 0.200 | 0.200 |
| GCN | 38,725 | 0.290 | 0.180 | 0.290 | 0.210 |
| GATv2 | 51,973 | 0.270 | 0.180 | 0.300 | 0.200 |
| GATv2 + E(2) aug. | 51,973 | 0.200 | 0.200 | 0.200 | 0.240 |
| EGNN (ours) | 65,147 | 0.200 | 0.200 | 0.200 | 0.200 |

Max EGNN logit drift under random E(2) transforms: `8.94e-08`

## 2. Graph construction ablation (EGNN, smaller budget)

| Topology | Edges / graph | Test acc. | Train time (min) |
|---|---:|---:|---:|
| delaunay | 245 | 0.200 | 0.0 |
| knn | 269 | 0.200 | 0.0 |
| complete | 598 | 0.200 | 0.0 |

## 3. Counter-strategy recommendation

| Method | Best-response acc. | Mean regret | Mean payoff | Acc. under random E(2) |
|---|---:|---:|---:|---:|
| Baseline: random strategy | 0.220 | 1.520 | 0.053 | n/a |
| Baseline: best fixed strategy | 0.180 | 1.595 | -0.022 | n/a |
| Label oracle (knows opp. strategy) | 0.570 | 0.377 | 1.196 | n/a |
| DeepSets-Q | 0.180 | 1.595 | -0.022 | 0.180 |
| GCN-Q | 0.340 | 1.432 | 0.141 | 0.340 |
| GATv2-Q | 0.340 | 1.432 | 0.141 | 0.340 |
| EGNN-Q (ours) | 0.340 | 1.432 | 0.141 | 0.340 |
