# SkillCorner test figures

[Open the full report](skillcorner-results.pdf) · [Model scores](model_scores.png) · [Phase counts](phase_support.png) · [F1 heatmap](phase_f1.png) · [Confidence histograms](confidence.png) · [Pitch graphs](pitch_graphs.png)

These figures cover **4,567 non-overlapping windows from three held-out matches**. Each window has one [SkillCorner](https://github.com/SkillCorner/opendata/tree/4340d274572876239c154c90bc507a9b3250a656/data/matches) label at its final sample. All six checkpoints reproduced the full confusion matrices in [the evaluation export](../../public/skillcorner.json).

![Comparison of test accuracy and macro F1 for all six models](model_scores.png)

## Explore each classifier

| Model | Recorded vs predicted | Learned features | Variance in PC1 + PC2 |
| --- | --- | --- | ---: |
| D₂ GATv2 | [Confusion matrix](confusion_d2.png) | [PCA](pca_d2.png) | 46.8% |
| SEAConv + LSTM | [Confusion matrix](confusion_sea.png) | [PCA](pca_sea.png) | 56.3% |
| EGNN + GRU | [Confusion matrix](confusion_temporal.png) | [PCA](pca_temporal.png) | 60.2% |
| Role-aware GNN | [Confusion matrix](confusion_role.png) | [PCA](pca_role.png) | 45.8% |
| GATv2 | [Confusion matrix](confusion_gatv2.png) | [PCA](pca_gatv2.png) | 49.8% |
| EGNN | [Confusion matrix](confusion_egnn.png) | [PCA](pca_egnn.png) | 40.3% |

- **Confusion matrices.** Read across a row to see where the predictions went for a given recorded phase. Each cell gives a percentage of that row and the raw count. The diagonal percentages measure recall.
- **PCA.** Each model supplies one feature vector per window immediately before its classification head. The feature vectors have 192 dimensions for the single-frame models and 32 for the sequence models. We subtract the feature means and fit PCA separately to each model's test representations for visualization only. The small plots isolate each ground-truth phase on the same axes. Overlap in two dimensions can hide separation in the remaining dimensions.
- **Confidence histograms.** The top predicted probability determines the bin. Green counts correct predictions and orange counts errors. Each bin spans five percentage points. High confidence can still accompany a wrong prediction.
- **Pitch graphs.** Both snapshots show a recorded Quick break. They come from the middle confidence rank among D₂ GATv2's correct and incorrect predictions for that phase. Lines show spatial neighbors. Goal connections are hidden for readability.

![Confidence histograms showing correct and incorrect predictions for all six models](confidence.png)

## Regenerate the figures

From the repository root, install the [project dependencies](../../requirements.txt). The public export alone supports the model comparison, phase counts, F1 heatmap and all six confusion matrices.

```sh
python experiments/plot_skillcorner.py --summary-only --output results/skillcorner-summary
```

For the full set, use the prepared matches and matching checkpoints in `.skillcorner/`. The [plotting command](../../experiments/plot_skillcorner.py) checks the dataset fingerprint, checkpoint epochs and confusion matrices before plotting. It runs inference without training. ReportLab is optional and only needed for the PDF.

```sh
python -m pip install reportlab
python experiments/plot_skillcorner.py --pdf
```

For a new experiment, run `python experiments/run_skillcorner.py run` first. This trains or reuses the checkpoints and replaces the default replay export. Use `--work`, `--report` and `--output` on the plotting command to keep alternate experiments separate. Report figures describe the saved run and may change after retraining.
