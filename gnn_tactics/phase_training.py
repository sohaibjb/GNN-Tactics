"""Match-level splits, PyTorch training, and evaluation for SkillCorner phases."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .phase_models import PhaseClassifier
from .skillcorner import SCHEMA, REVISION


def load_matches(cache: Path, ids):
    games, teams = [], {}
    for match in ids:
        path = cache / f"{match}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run prepare for the same match IDs first.")
        with np.load(path, allow_pickle=False) as data:
            if int(data["schema"]) != SCHEMA or str(data["source"]) != REVISION:
                raise ValueError(f"Stale {path}. Prepare again with --rebuild.")
            teams[match] = data["teams"].tolist()
            games.append({k: data[k] for k in data.files if k not in ("schema", "source", "teams")})
            if not (games[-1]["match"] == match).all():
                raise ValueError(f"Wrong match in {path}")
    return {**{k: np.concatenate([g[k] for g in games]) for k in games[0]}, "teams": teams}


def dataset_id(cache, splits):
    digest = hashlib.sha256(json.dumps(splits, sort_keys=True).encode())
    for matches in splits.values():
        for match in matches:
            with (cache / f"{match}.npz").open("rb") as f:
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(block)
    return digest.hexdigest()


def target(data, labels):
    lookup = {label: i for i, label in enumerate(labels)}
    unseen = set(data["label"]) - set(lookup)
    if unseen:
        raise ValueError(f"Classes absent from training games: {sorted(unseen)}. Add more training matches.")
    return np.asarray([lookup[label] for label in data["label"]], dtype=np.int64)


def metrics(truth, predictions, labels):
    """Unweighted class means over labels present in the ground truth."""
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
    np.add.at(matrix, (truth, predictions), 1)
    actual, guessed = matrix.sum(1), matrix.sum(0)
    tp = matrix.diagonal()
    precision = tp / np.maximum(guessed, 1)
    recall = tp / np.maximum(actual, 1)
    f1 = 2 * tp / np.maximum(actual + guessed, 1)
    present = actual > 0
    return {
        "accuracy": float(tp.sum() / len(truth)),
        "precision": float(precision[present].mean()), "recall": float(recall[present].mean()),
        "f1": float(f1[present].mean()), "samples": len(truth), "confusion": matrix.tolist(),
        "classes": {label: dict(support=int(actual[i]), precision=float(precision[i]),
                                recall=float(recall[i]), f1=float(f1[i])) for i, label in enumerate(labels)},
    }


def inputs(data, rows, device):
    return tuple(torch.from_numpy(data[key][rows]).to(device) for key in ("frames", "roles", "edges"))


@torch.no_grad()
def predict(model, data, batch, device):
    model.eval()
    chunks = []
    for start in range(0, len(data["frames"]), batch):
        logits = model(*inputs(data, slice(start, start + batch), device))
        chunks.append(logits.softmax(1).cpu().numpy())
    return np.concatenate(chunks)


def load_checkpoint(path, identifier, labels, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["dataset"] != identifier or state["labels"] != labels or state["name"] != path.stem):
        raise ValueError(f"{path} does not match this dataset or split. Use --retrain or a new --work folder.")
    model = PhaseClassifier(state["name"], len(labels), state["hidden"])
    model.load_state_dict(state["weights"])
    return model.to(device).eval(), state["epoch"]


def train(name, train_data, validation, labels, identifier, path, args):
    if path.exists() and not args.retrain:
        load_checkpoint(path, identifier, labels, "cpu")
        print(f"Reusing {path}. Use --retrain to replace it.", flush=True)
        return
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = PhaseClassifier(name, len(labels), args.hidden).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    y, val_y = target(train_data, labels), target(validation, labels)
    weights = torch.as_tensor(np.bincount(y), dtype=torch.float32, device=args.device).rsqrt()
    best, best_epoch = -1., 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(y))
        loss_sum = 0.
        for start in range(0, len(y), args.batch):
            idx = order[start:start + args.batch]
            optimizer.zero_grad(set_to_none=True)
            logits = model(*inputs(train_data, idx, args.device))
            loss = F.cross_entropy(logits, torch.from_numpy(y[idx]).to(args.device), weight=weights)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite {name} loss. Check coordinates or lower --lr.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            loss_sum += loss.item() * len(idx)
        val = predict(model, validation, args.batch, args.device)
        score = metrics(val_y, val.argmax(1), labels)["f1"]
        print(f"{name} {epoch}/{args.epochs} loss {loss_sum/len(y):.4f} validation macro F1 {score:.4f}",
              flush=True)
        if score > best:
            best, best_epoch = score, epoch
            state = dict(name=name, labels=labels, dataset=identifier, epoch=epoch, hidden=args.hidden,
                         seed=args.seed, val_f1=score, weights=model.state_dict())
            torch.save(state, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
        if epoch - best_epoch >= args.patience:
            break
