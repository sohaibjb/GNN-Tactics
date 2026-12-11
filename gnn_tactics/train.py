"""Training / evaluation loops for both tasks."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from .graph import collate, random_e2_batch


def batches(graphs, bs, shuffle=False, rng=None):
    idx = rng.permutation(len(graphs)) if shuffle else np.arange(len(graphs))
    for i in range(0, len(idx), bs):
        yield collate([graphs[j] for j in idx[i:i + bs]])


def _fit(model, train, val, loss_fn, score_fn, epochs, lr, bs, augment, seed, verbose, tag):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(train) / bs)))
    best, best_state, hist = -np.inf, None, []
    for ep in range(epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for b in batches(train, bs, True, rng):
            if augment:
                b = random_e2_batch(b, gen)
            loss = loss_fn(model, b)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * b.num_graphs
        val_score = score_fn(model, val)
        hist.append(dict(epoch=ep, loss=tot / len(train), val=val_score))
        if val_score > best:
            best, best_state = val_score, copy.deepcopy(model.state_dict())
        if verbose:
            print(f"  [{tag}] ep {ep:2d}  loss {tot / len(train):.4f}  val {val_score:.4f}  ({time.time() - t0:.1f}s)", flush=True)
    model.load_state_dict(best_state)
    return hist


# ------------------------------------------------------------------ strategy recognition
@torch.no_grad()
def predict_classifier(model, graphs, bs=256):
    model.eval()
    return torch.cat([model(b).argmax(-1) for b in batches(graphs, bs)]).numpy()


def accuracy(model, graphs):
    y = np.array([g.y.item() for g in graphs])
    return float((predict_classifier(model, graphs) == y).mean())


def train_classifier(model, train, val, epochs=30, lr=3e-3, bs=64, augment=False, seed=0, verbose=True, tag=""):
    loss_fn = lambda m, b: F.cross_entropy(m(b), b.y, label_smoothing=0.05)
    return _fit(model, train, val, loss_fn, accuracy, epochs, lr, bs, augment, seed, verbose, tag)


# ------------------------------------------------------------------ counter-strategy
@torch.no_grad()
def q_values(model, graphs, bs=256):
    model.eval()
    return torch.cat([model.q_all(b) for b in batches(graphs, bs)]).numpy()


def counter_metrics_from_choice(choice, graphs):
    P = np.stack([g.extra["payoff"].numpy() for g in graphs])
    best = P.argmax(1)
    achieved = P[np.arange(len(P)), choice]
    return dict(best_response_acc=float((choice == best).mean()),
                mean_regret=float((P.max(1) - achieved).mean()),
                mean_payoff=float(achieved.mean()))


@torch.no_grad()
def observed_mse(model, graphs, bs=256):
    model.eval()
    err = [((model(b, b.extra["s_A"]) - b.extra["outcome"]) ** 2).sum().item() for b in batches(graphs, bs)]
    return float(np.sum(err) / len(graphs))


def counter_metrics(model, graphs):
    return counter_metrics_from_choice(q_values(model, graphs).argmax(1), graphs)


def train_qnet(model, train, val, epochs=30, lr=3e-3, bs=64, augment=False, seed=0, verbose=True, tag=""):
    loss_fn = lambda m, b: F.mse_loss(m(b, b.extra["s_A"]), b.extra["outcome"])
    # Model selection uses only *observable* data (logged outcomes), never the hidden payoffs.
    score_fn = lambda m, g: -observed_mse(m, g)
    return _fit(model, train, val, loss_fn, score_fn, epochs, lr, bs, augment, seed, verbose, tag)
