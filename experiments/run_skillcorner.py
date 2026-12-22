"""Prepare SkillCorner, train selected classifiers and export replay data on demand."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gnn_tactics.phase_export import export, write_json
from gnn_tactics.phase_models import MODELS
from gnn_tactics.phase_training import dataset_id, load_matches, train
from gnn_tactics.skillcorner import MATCHES, REVISION, prepare, split_matches


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "train", "export", "run"],
                   help="run performs all three stages. export evaluates saved checkpoints.")
    p.add_argument("--work", type=Path, default=ROOT / ".skillcorner", help="Private raw/cache/checkpoint directory")
    p.add_argument("--data", type=Path, help="Path to an existing SkillCorner data/matches folder")
    p.add_argument("--matches", nargs="+", default=MATCHES, choices=MATCHES, metavar="ID")
    p.add_argument("--offline", action="store_true", help="Require complete local data during preparation")
    p.add_argument("--rebuild", action="store_true", help="Reparse even if matching prepared files exist")
    p.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    p.add_argument("--epochs", type=positive, default=20)
    p.add_argument("--patience", type=positive, default=5)
    p.add_argument("--batch", type=positive, default=16)
    p.add_argument("--hidden", type=positive, default=32)
    p.add_argument("--lr", type=float, default=.002)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--retrain", action="store_true", help="Replace selected checkpoints")
    p.add_argument("--clips", type=positive, default=3, help="Maximum replay clips per test match")
    p.add_argument("--output", type=Path, default=ROOT / "public" / "skillcorner.json")
    args = p.parse_args(argv)
    if args.hidden % 4 or not 0 < args.lr < 1:
        p.error("Use a hidden width divisible by 4 and a learning rate between 0 and 1.")
    args.models = list(dict.fromkeys(args.models))
    args.matches = sorted(set(args.matches))
    if args.stage != "prepare" and len(args.matches) < 3:
        p.error("Select at least three matches to split by game.")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    cache = args.work / "prepared"
    if args.stage in ("prepare", "run"):
        prepare(args.data or args.work / "matches", cache, args.matches, args.offline, args.rebuild)
        if args.stage == "prepare":
            return
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment. Use --device cpu or auto.")
    splits = split_matches(args.matches)
    if not all((cache / f"{game}.npz").is_file() for game in args.matches):
        raise FileNotFoundError("Prepared files missing. Run prepare with the same --work and --matches first.")
    identifier = dataset_id(cache, splits)
    checkpoints = args.work / "checkpoints" / identifier[:16]
    checkpoints.mkdir(parents=True, exist_ok=True)
    train_data = load_matches(cache, splits["train"])
    labels = sorted(set(train_data["label"].tolist()))
    if len(labels) < 2:
        raise ValueError("Training data requires at least two phases of play.")
    print("Device:", args.device, "Classes:", labels, "Split:", splits, flush=True)
    write_json(checkpoints / "split.json", dict(source=REVISION, dataset=identifier,
                                                splits=splits, labels=labels))
    if args.stage in ("train", "run"):
        validation = load_matches(cache, splits["validation"])
        for name in args.models:
            train(name, train_data, validation, labels, identifier, checkpoints / f"{name}.pt", args)
        del validation
    if args.stage in ("export", "run"):
        test = load_matches(cache, splits["test"])
        export(args, train_data, test, labels, splits, identifier, checkpoints, args.output)


if __name__ == "__main__":
    main()
