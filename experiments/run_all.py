"""
Run every experiment end to end and write results/ (JSON, markdown table, figures).

  python experiments/run_all.py            # full run (~45 min on one CPU core)
  python experiments/run_all.py --quick    # smoke test (~2 min)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gnn_tactics import viz  # noqa: E402
from gnn_tactics.data import N_STRAT, STRATEGIES, generate_scenes  # noqa: E402
from gnn_tactics.explain import coordinate_attribution  # noqa: E402
from gnn_tactics.graph import collate, scene_to_graph, transform_dataset  # noqa: E402
from gnn_tactics.models import CounterQNet, StrategyClassifier  # noqa: E402
from gnn_tactics.train import (accuracy, batches, counter_metrics, counter_metrics_from_choice,  # noqa: E402
                               predict_classifier, train_classifier, train_qnet)

TRANSFORMS = ["canonical", "half_time_flip", "mirror", "random_E2"]
OUT = Path(__file__).resolve().parents[1] / "results"
FIG = OUT / "figures"


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def main(quick: bool, ablation: bool):
    torch.set_num_threads(max(1, torch.get_num_threads()))
    FIG.mkdir(parents=True, exist_ok=True)
    cfg = dict(n_train=6000, n_val=1000, n_test=2000, epochs=30,
               q_train=10000, q_val=1500, q_test=2000, q_epochs=25,
               abl_train=3000, abl_epochs=20)
    if quick:
        cfg = {k: max(2, v // 20) if "epoch" not in k else 2 for k, v in cfg.items()}
    results = dict(config=cfg)
    t_start = time.time()

    # ------------------------------------------------------------- data
    print("Generating scenes ...", flush=True)
    rec_scenes = {k: generate_scenes(cfg[f"n_{k}"], seed=s) for k, s in [("train", 1), ("val", 2), ("test", 3)]}
    rec = {k: [scene_to_graph(s) for s in v] for k, v in rec_scenes.items()}
    rec_test_variants = {t: transform_dataset(rec["test"], t, seed=7) for t in TRANSFORMS}

    gallery = {}
    for s in rec_scenes["test"]:
        gallery.setdefault(STRATEGIES[s.s_A], scene_to_graph(s))
    if len(gallery) == N_STRAT:
        viz.strategy_gallery(gallery, FIG / "01_strategy_gallery.png")

    # ------------------------------------------------------------- exp 1: strategy recognition
    print("\n=== Experiment 1: strategy recognition + E(2) robustness ===", flush=True)
    # EGNN uses hidden=48 so its parameter count is comparable to GATv2's.
    specs = [("DeepSets", "deepsets", False, 64), ("GCN", "gcn", False, 64), ("GATv2", "gatv2", False, 64),
             ("GATv2 + E(2) aug.", "gatv2", True, 64), ("EGNN (ours)", "egnn", False, 48)]
    rec_res, models = {}, {}
    for name, enc, aug, hid in specs:
        torch.manual_seed(0)
        m = StrategyClassifier(enc, hidden=hid)
        t0 = time.time()
        train_classifier(m, rec["train"], rec["val"], epochs=cfg["epochs"], augment=aug, tag=name)
        rec_res[name] = {t: accuracy(m, rec_test_variants[t]) for t in TRANSFORMS}
        rec_res[name]["params"] = n_params(m)
        rec_res[name]["train_min"] = (time.time() - t0) / 60
        models[name] = m
        print(f"  {name:20s}", {k: round(v, 3) for k, v in rec_res[name].items()}, flush=True)
    results["recognition"] = rec_res
    viz.robustness_plot({k: {t: v[t] for t in TRANSFORMS} for k, v in rec_res.items()},
                        FIG / "02_recognition_robustness.png")

    egnn = models["EGNN (ours)"]
    y = np.array([g.y.item() for g in rec["test"]])
    viz.confusion_plot(y, predict_classifier(egnn, rec["test"]), FIG / "03_confusion_egnn.png",
                       "EGNN strategy recognition (test)")
    with torch.no_grad():
        egnn.eval()
        Z = torch.cat([egnn.embed(b) for b in batches(rec["test"], 256)]).numpy()
    viz.embedding_plot(Z, y, FIG / "04_embedding_pca.png", "EGNN graph embeddings cluster by strategy")

    # numerical invariance check on a trained model
    with torch.no_grad():
        a = torch.cat([egnn(b) for b in batches(rec_test_variants["canonical"][:256], 256)])
        b = torch.cat([egnn(b) for b in batches(rec_test_variants["random_E2"][:256], 256)])
    results["egnn_max_logit_drift_under_E2"] = float((a - b).abs().max())

    # ------------------------------------------------------------- exp 2: graph topology ablation
    if ablation:
        print("\n=== Experiment 2: graph construction ablation (EGNN) ===", flush=True)
        abl = {}
        sub_tr, sub_va = rec_scenes["train"][:cfg["abl_train"]], rec_scenes["val"]
        for mode in ["delaunay", "knn", "complete"]:
            tr = [scene_to_graph(s, mode=mode) for s in sub_tr]
            va = [scene_to_graph(s, mode=mode) for s in sub_va]
            te = [scene_to_graph(s, mode=mode) for s in rec_scenes["test"]]
            torch.manual_seed(0)
            m = StrategyClassifier("egnn", hidden=48)
            t0 = time.time()
            train_classifier(m, tr, va, epochs=cfg["abl_epochs"], tag=f"EGNN/{mode}", verbose=False)
            abl[mode] = dict(acc=accuracy(m, te), edges_per_graph=float(np.mean([g.edge_index.shape[1] for g in te])),
                             train_min=(time.time() - t0) / 60)
            print(f"  {mode:10s}", {k: round(v, 3) for k, v in abl[mode].items()}, flush=True)
        results["topology_ablation"] = abl

    # ------------------------------------------------------------- exp 3: counter-strategy
    print("\n=== Experiment 3: counter-strategy recommendation ===", flush=True)
    q_scenes = {k: generate_scenes(cfg[f"q_{k}"], seed=s) for k, s in [("train", 11), ("val", 12), ("test", 13)]}
    q = {k: [scene_to_graph(s, teams=("B",)) for s in v] for k, v in q_scenes.items()}
    q_test_E2 = transform_dataset(q["test"], "random_E2", seed=7)

    # Baselines estimated from the *logged* training outcomes only.
    sA = np.array([s.s_A for s in q_scenes["train"]])
    sB = np.array([s.s_B for s in q_scenes["train"]])
    out = np.array([s.outcome for s in q_scenes["train"]])
    fixed = int(np.argmax([out[sA == a].mean() for a in range(N_STRAT)]))
    table = np.array([[out[(sA == a) & (sB == b)].mean() for b in range(N_STRAT)] for a in range(N_STRAT)])
    test_sB = np.array([s.s_B for s in q_scenes["test"]])
    rng = np.random.default_rng(0)
    rows = [
        ("Baseline: random strategy", counter_metrics_from_choice(rng.integers(N_STRAT, size=len(test_sB)), q["test"])),
        ("Baseline: best fixed strategy", counter_metrics_from_choice(np.full(len(test_sB), fixed), q["test"])),
        ("Label oracle (knows opp. strategy)", counter_metrics_from_choice(table[:, test_sB].argmax(0), q["test"])),
    ]
    q_res = {r[0]: dict(r[1]) for r in rows}
    q_models = {}
    for name, enc, hid in [("DeepSets-Q", "deepsets", 64), ("GCN-Q", "gcn", 64), ("GATv2-Q", "gatv2", 64),
                           ("EGNN-Q (ours)", "egnn", 48)]:
        torch.manual_seed(0)
        m = CounterQNet(enc, hidden=hid)
        t0 = time.time()
        train_qnet(m, q["train"], q["val"], epochs=cfg["q_epochs"], tag=name)
        q_res[name] = counter_metrics(m, q["test"])
        q_res[name]["random_E2_best_response_acc"] = counter_metrics(m, q_test_E2)["best_response_acc"]
        q_res[name]["params"] = n_params(m)
        q_res[name]["train_min"] = (time.time() - t0) / 60
        q_models[name] = m
        rows.append((name, q_res[name]))
        print(f"  {name:18s}", {k: round(v, 3) for k, v in q_res[name].items()}, flush=True)
    results["counter"] = q_res
    results["counter_label_table"] = table.round(3).tolist()
    viz.counter_bar_plot(rows, FIG / "05_counter_strategy.png")

    # ------------------------------------------------------------- exp 4: explanations
    qm = q_models["EGNN-Q (ours)"]
    picks, seen = [], set()
    for g in q["test"]:
        sb = int(g.extra["s_B"])
        if sb not in seen and sb in (0, 1, 2, 3, 4):
            seen.add(sb)
            picks.append(g)
        if len(picks) == 3:
            break
    with torch.no_grad():
        qvals = qm.q_all(collate(picks)).numpy()
    chosen = qvals.argmax(1)
    grads = [coordinate_attribution(qm, g, int(c))[1] for g, c in zip(picks, chosen)]
    viz.attribution_plot(picks, qvals, grads, chosen, FIG / "06_counter_attribution.png")

    results["total_minutes"] = (time.time() - t_start) / 60
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    write_markdown(results)
    print(f"\nDone in {results['total_minutes']:.1f} min. Results in {OUT}")


def write_markdown(r):
    L = ["# Results", "", "## 1. Strategy recognition (5 classes, test accuracy)", "",
         "| Model | Params | Canonical | Half-time flip | Mirror | Random E(2) |", "|---|---:|---:|---:|---:|---:|"]
    for k, v in r["recognition"].items():
        L.append(f"| {k} | {v['params']:,} | {v['canonical']:.3f} | {v['half_time_flip']:.3f} | {v['mirror']:.3f} | {v['random_E2']:.3f} |")
    L += ["", f"Max EGNN logit drift under random E(2) transforms: `{r['egnn_max_logit_drift_under_E2']:.2e}`", ""]
    if "topology_ablation" in r:
        L += ["## 2. Graph construction ablation (EGNN, smaller budget)", "",
              "| Topology | Edges / graph | Test acc. | Train time (min) |", "|---|---:|---:|---:|"]
        for k, v in r["topology_ablation"].items():
            L.append(f"| {k} | {v['edges_per_graph']:.0f} | {v['acc']:.3f} | {v['train_min']:.1f} |")
        L.append("")
    L += ["## 3. Counter-strategy recommendation", "",
          "| Method | Best-response acc. | Mean regret | Mean payoff | Acc. under random E(2) |", "|---|---:|---:|---:|---:|"]
    for k, v in r["counter"].items():
        e2 = f"{v['random_E2_best_response_acc']:.3f}" if "random_E2_best_response_acc" in v else "n/a"
        L.append(f"| {k} | {v['best_response_acc']:.3f} | {v['mean_regret']:.3f} | {v['mean_payoff']:.3f} | {e2} |")
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-ablation", action="store_true")
    a = ap.parse_args()
    main(a.quick, not a.no_ablation)
