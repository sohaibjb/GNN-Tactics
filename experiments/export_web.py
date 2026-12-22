"""Train the two web models and export weights and numerical parity fixtures."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gnn_tactics.data import STRATEGIES, generate_scenes
from gnn_tactics.graph import collate, scene_to_graph
from gnn_tactics.models import CounterQNet, StrategyClassifier
from gnn_tactics.train import accuracy, counter_metrics, train_classifier, train_qnet


class OnDevice(torch.nn.Module):
    """Keep the existing training loops and datasets on CPU, move a batch at a time."""

    def __init__(self, model, device):
        super().__init__()
        self.model = model.to(device)
        self.device = device

    def forward(self, batch, *args):
        inputs = SimpleNamespace(**{
            k: v.to(self.device) if torch.is_tensor(v) else v
            for k, v in vars(batch).items()
        })
        return self.model(inputs, *(v.to(self.device) for v in args)).cpu()


def web_graph(scene, counter):
    g = scene_to_graph(scene, teams=("B",) if counter else ("A", "B"))
    # A shared side may appear in both orders in SciPy simplices. The web
    # triangulation keeps each directed edge once, regardless of triangle order.
    g.edge_index = torch.from_numpy(np.unique(g.edge_index.numpy(), axis=1))
    return g


def train(counter, device):
    torch.manual_seed(0)
    seed, n, epochs = (11, 10000, 25) if counter else (1, 6000, 30)
    name = "counter" if counter else "recognition"
    model = (CounterQNet if counter else StrategyClassifier)("egnn", hidden=32)

    def dataset(size, offset):
        return [web_graph(s, counter) for s in generate_scenes(size, seed + offset)]

    print(f"Generating {name} graphs for {device}", flush=True)
    train_fn = train_qnet if counter else train_classifier
    train_fn(OnDevice(model, device), dataset(n, 0), dataset(1000, 1),
             epochs=epochs, tag=name)
    model.cpu().eval()
    test = dataset(2000, 2)
    score = (counter_metrics(model, test)["best_response_acc"] if counter
             else accuracy(model, test))
    print(f"{name} accuracy: {score:.4f}", flush=True)
    weights = {k: v.flatten().tolist() for k, v in model.state_dict().items()}
    output = ROOT / "public" / "models"
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{name}.json").write_text(json.dumps(
        dict(strategies=STRATEGIES, accuracy=score, testSize=len(test), weights=weights),
        separators=(",", ":"), allow_nan=False), encoding="utf-8")
    return model


@torch.no_grad()
def reference(clf, q):
    fixtures = []
    for s in generate_scenes(3, 42):
        g = web_graph(s, False)
        fixtures.append(dict(
            nodes=[dict(x=float(p[0]), y=float(p[1]), vx=float(v[0]), vy=float(v[1]),
                        role=int(r)) for p, v, r in zip(
                            np.vstack([s.posA, s.posB, s.ball]),
                            np.vstack([s.velA, s.velB, [0, 0]]), g.node_type)],
            logits=clf(collate([g]))[0].tolist(),
            scores=q.q_all(collate([web_graph(s, True)]))[0].tolist()))
    (ROOT / "tests" / "web_reference.json").write_text(
        json.dumps(fixtures, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    reference(train(False, device), train(True, device))
