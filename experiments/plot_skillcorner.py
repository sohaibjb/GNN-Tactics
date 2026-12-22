"""Plot held-out SkillCorner evaluation results without training or modifying checkpoints."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def project_pca(embeddings):
    """Center features, preserve their scale and project onto two principal axes."""
    centered = np.asarray(embeddings, dtype=np.float64)
    centered = centered - centered.mean(axis=0)
    _, singular, axes = np.linalg.svd(centered, full_matrices=False)
    variance = singular ** 2
    if len(variance) < 2 or not variance.sum():
        raise ValueError("PCA requires at least two features, two samples and nonzero variance.")
    # Orient each axis deterministically for consistent plots across SVD libraries.
    basis = axes[:2].copy()
    basis *= np.sign(basis[np.arange(2), np.abs(basis).argmax(axis=1)])[:, None]
    return centered @ basis.T, variance[:2] / variance.sum()


def evaluate(report, work, device, batch):
    import torch
    from gnn_tactics.phase_training import dataset_id, load_checkpoint, load_matches, metrics, predict, target

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    labels, splits = report["labels"], report["splits"]
    cache = work / "prepared"
    identifier = dataset_id(cache, splits)
    if identifier != report["dataset"]:
        raise ValueError("Prepared data differs from the replay export. Use the matching --work directory.")
    test = load_matches(cache, splits["test"])
    truth = target(test, labels)
    results = {}
    for key, score in report["models"].items():
        path = work / "checkpoints" / identifier[:16] / (key + ".pt")
        model, epoch = load_checkpoint(path, identifier, labels, device)
        if epoch != score["epoch"]:
            raise ValueError(f"{key} checkpoint epoch differs from the export.")
        # Hook the common head after graph pooling, temporal aggregation or D2 averaging.
        chunks = []
        hook = model.head.register_forward_pre_hook(
            lambda module, inputs: chunks.append(inputs[0].detach().cpu().numpy()))
        try:
            probabilities = predict(model, test, batch, device)
        finally:
            hook.remove()
        predicted = probabilities.argmax(axis=1)
        observed = metrics(truth, predicted, labels)
        if observed["confusion"] != score["confusion"]:
            raise ValueError(f"{key} predictions disagree with the exported confusion matrix. "
                             "Check the model, device and batch size.")
        features = np.concatenate(chunks)
        coordinates, explained = project_pca(features)
        results[key] = dict(predicted=predicted, confidence=probabilities.max(axis=1),
                            coordinates=coordinates, explained=explained, width=features.shape[1])
        print(f"{key} verified on {len(truth)} windows, {features.shape[1]} features, "
              f"PC1 + PC2 explain {explained.sum():.1%}", flush=True)
    return test, truth, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "public/skillcorner.json")
    parser.add_argument("--work", type=Path, default=ROOT / ".skillcorner")
    parser.add_argument("--output", type=Path, default=ROOT / "results/skillcorner")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--summary-only", action="store_true",
                        help="Use just the exported metrics for comparisons and confusion matrices.")
    parser.add_argument("--pdf", action="store_true", help="Also bundle figures with ReportLab.")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if not report.get("models"):
        parser.error("A completed SkillCorner export is required.")
    if not args.summary_only and not (args.work / "checkpoints").is_dir():
        parser.error("Provide matching prepared data and checkpoints or use --summary-only.")
    data = None if args.summary_only else evaluate(report, args.work, args.device, args.batch)
    from gnn_tactics.phase_figures import render
    render(report, data, args.output, args.pdf)


if __name__ == "__main__":
    main()
