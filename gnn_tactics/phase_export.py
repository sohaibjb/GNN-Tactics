"""Export scored held-out sequences for static playback and historical comparisons."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .phase_models import MODELS
from .phase_training import load_checkpoint, metrics, predict, target
from .skillcorner import FPS, REVISION, STEPS, STRIDE


def shape(frames):
    """Ball location, defensive shape and motion at the observation instant."""
    opposition = frames[:, -1, 11:22, :]
    ball = frames[:, -1, 22, :2]
    distance = np.linalg.norm(opposition[:, :, :2] - ball[:, None, :], axis=2)
    return np.column_stack((ball, opposition.mean(1), opposition[:, :, :2].std(1),
                            np.sort(opposition[:, :, 0], axis=1)[:, -3], distance.min(1)))


class History:
    """One observation per training phase. No held-out outcomes enter the index."""

    def __init__(self, train):
        keys = np.stack((train["match"].astype(int), train["phase"]), 1)
        rows = np.unique(keys, axis=0, return_index=True)[1]
        rows = rows[train["shot"][rows] >= 0]
        self.shots = train["shot"][rows]
        self.labels = train["label"][rows]
        self.features = shape(train["frames"][rows])
        self.scale = self.features.std(0).clip(min=.1) if len(rows) else 1

    def lookup(self, frames, k=80):
        if not len(self.labels):
            return []
        diff = (self.features - shape(frames[:1])) / self.scale
        nearest = np.argsort((diff ** 2).sum(1))[:k]
        results = []
        for name in np.unique(self.labels[nearest]):
            subset = nearest[self.labels[nearest] == name]
            if len(subset) >= 3:
                results.append(dict(phase=str(name), shots=int(self.shots[subset].sum()), count=len(subset)))
        return sorted(results, key=lambda r: -r["shots"] / r["count"])


def clip_indices(test, per_game):
    """Prefer long uninterrupted sequences, sampling different phases before repeats."""
    for match in test["teams"]:
        rows = np.flatnonzero(test["match"] == match)
        cuts = (np.diff(test["frame"][rows]) != STEPS * STRIDE)
        for key in ("phase", "period", "home"):
            cuts |= test[key][rows[1:]] != test[key][rows[:-1]]
        cuts |= (test["lineup"][rows[1:]] != test["lineup"][rows[:-1]]).any(1)
        runs = np.split(rows, np.flatnonzero(cuts) + 1)
        runs = sorted((r for r in runs if len(r) >= 2), key=len, reverse=True)
        seen = set()
        chosen, extra = [], []
        for run in runs:
            label = test["label"][run[0]]
            (extra if label in seen else chosen).append(run[:7])
            seen.add(label)
        yield from (chosen + extra)[:per_game]


def sliding_clip(test, rows):
    # Consecutive observations are exactly STEPS apart. At each playback instant
    # rebuild the same trailing window the model saw during training.
    clip = {}
    for key in ("frames", "edges"):
        array = test[key][rows]
        series = array.reshape(-1, *array.shape[2:])
        clip[key] = np.stack([series[end - STEPS:end] for end in range(STEPS, len(series) + 1)])
    clip["roles"] = np.repeat(test["roles"][rows[:1]], len(clip["frames"]), axis=0)
    return clip


def write_json(path: Path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(content, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                       encoding="utf-8")
    partial.replace(path)


def export(args, train, test, labels, splits, identifier, checkpoints, output):
    y = target(test, labels)
    history = History(train)
    sequences, clips = [], []
    for rows in clip_indices(test, args.clips):
        seq = sliding_clip(test, rows)
        sequences.append(seq)
        i = rows[0]
        match = str(test["match"][i])
        teams = test["teams"][match]
        clips.append(dict(match=match, teams=teams if test["home"][i] else teams[::-1],
                          period=int(test["period"][i]), clock=str(test["clock"][i]),
                          label=str(test["label"][i]), roles=test["roles"][i].tolist(),
                          numbers=test["numbers"][i].tolist(),
                          frames=seq["frames"][:, -1].astype(float).round(2).tolist(),
                          history=history.lookup(seq["frames"]), predictions={}))
    if not clips:
        raise ValueError("No consecutive test windows suitable for a replay. Include more complete games.")
    report = {}
    for name in args.models:
        path = checkpoints / f"{name}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Train {name} first or choose available checkpoints with --models.")
        model, epoch = load_checkpoint(path, identifier, labels, args.device)
        predicted = predict(model, test, args.batch, args.device)
        result = metrics(y, predicted.argmax(1), labels)
        report[name] = dict(title=MODELS[name], epoch=epoch, **result)
        print(f"{name} test accuracy {result['accuracy']:.2%}, macro F1 {result['f1']:.4f}", flush=True)
        for data, clip in zip(sequences, clips):
            scores = predict(model, data, args.batch, args.device)
            clip["predictions"][name] = scores.astype(float).round(6).tolist()
    summary = dict(version=1, source=REVISION, dataset=identifier, splits=splits, labels=labels,
                   models=report, fps=FPS)
    write_json(args.work / "metrics.json", summary)
    write_json(output, {**summary, "clips": clips})
    print(f"Saved {len(clips)} scored clips to {output}. Run npm run dev to open Match replay.")
