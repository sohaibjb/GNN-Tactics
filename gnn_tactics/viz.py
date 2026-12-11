"""Plotting helpers: pitch, scene graphs, results."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, Rectangle

from .data import HALF_L, HALF_W, STRATEGIES
from .graph import POS_SCALE, T_BALL, T_GOAL, TEAM_A, VEL_SCALE

COL_A, COL_B, COL_BALL = "#4C72B0", "#DD8452", "#222222"
PRETTY = {s: s.replace("_", " ").title() for s in STRATEGIES}

plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "axes.titlesize": 11,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def draw_pitch(ax, line="#9a9a9a", grass="#f4f8f1"):
    ax.add_patch(Rectangle((-HALF_L, -HALF_W), 2 * HALF_L, 2 * HALF_W, fc=grass, ec=line, lw=1, zorder=0))
    ax.plot([0, 0], [-HALF_W, HALF_W], color=line, lw=1, zorder=0)
    ax.add_patch(Circle((0, 0), 9.15, fill=False, ec=line, lw=1, zorder=0))
    for sx in (-1, 1):
        ax.add_patch(Rectangle((sx * HALF_L - (16.5 if sx > 0 else 0), -20.16), 16.5, 40.32, fill=False, ec=line, lw=1, zorder=0))
        ax.add_patch(Rectangle((sx * HALF_L - (5.5 if sx > 0 else 0), -9.16), 5.5, 18.32, fill=False, ec=line, lw=1, zorder=0))
        ax.add_patch(Arc((sx * (HALF_L - 11), 0), 18.3, 18.3, theta1=127 if sx > 0 else -53,
                         theta2=233 if sx > 0 else 53, ec=line, lw=1, zorder=0))
    ax.set_xlim(-HALF_L - 3, HALF_L + 3)
    ax.set_ylim(-HALF_W - 3, HALF_W + 3)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_graph(ax, g, show_vel=True, show_edges=True, title=None, alpha_edges=0.35):
    pos = g.pos.numpy() * POS_SCALE
    vel = g.vel.numpy() * VEL_SCALE
    nt, team = g.node_type.numpy(), g.h[:, :3].argmax(1).numpy()
    draw_pitch(ax)
    if show_edges:
        src, dst = g.edge_index.numpy()
        for s, d in zip(src, dst):
            if s < d and nt[s] != T_GOAL and nt[d] != T_GOAL:
                same = team[s] == team[d]
                c = (COL_A if team[s] == TEAM_A else COL_B) if same else "#999999"
                ax.plot(*pos[[s, d]].T, color=c, lw=0.7 if same else 0.5, alpha=alpha_edges, zorder=1)
    players = nt < T_BALL
    cols = np.where(team == TEAM_A, COL_A, COL_B)
    ax.scatter(*pos[players].T, c=cols[players], s=46, edgecolor="white", lw=0.8, zorder=3)
    if show_vel:
        ax.quiver(*pos[players].T, *vel[players].T, color=cols[players], angles="xy",
                  scale_units="xy", scale=0.45, width=0.004, alpha=0.8, zorder=2)
    b = nt == T_BALL
    ax.scatter(*pos[b].T, c="white", edgecolor=COL_BALL, s=40, lw=1.4, zorder=4)
    if title:
        ax.set_title(title)


def strategy_gallery(scenes_by_strategy, path):
    fig, axes = plt.subplots(1, len(STRATEGIES), figsize=(4.2 * len(STRATEGIES), 3.3))
    for ax, s in zip(axes, STRATEGIES):
        plot_graph(ax, scenes_by_strategy[s], title=f"Team A: {PRETTY[s]}")
    fig.suptitle("Players as graph nodes (Delaunay edges = spatial adjacency, arrows = velocity). "
                 "Blue attacks left → right.", fontsize=11, y=1.02)
    fig.savefig(path)
    plt.close(fig)


def robustness_plot(results, path):
    """results: {model: {transform: acc}}"""
    models = list(results)
    transforms = list(next(iter(results.values())))
    x = np.arange(len(models))
    w = 0.8 / len(transforms)
    colors = ["#4C72B0", "#55A868", "#8172B3", "#C44E52"]
    hatches = ["", "//", "..", "xx"]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for i, t in enumerate(transforms):
        vals = [results[m][t] for m in models]
        bars = ax.bar(x + (i - (len(transforms) - 1) / 2) * w, vals, w, label=t.replace("_", " "),
                      color=colors[i % 4], hatch=hatches[i % 4], edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.axhline(1 / len(STRATEGIES), color="grey", ls="--", lw=1)
    ax.text(len(models) - 0.5, 1 / len(STRATEGIES) + 0.015, "chance", color="grey", fontsize=8, ha="right")
    ax.set_xticks(x, models)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Test accuracy")
    ax.set_title("Only the E(2)-equivariant GNN keeps its accuracy when the coordinate frame changes")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path)
    plt.close(fig)


def confusion_plot(y, pred, path, title):
    n = len(STRATEGIES)
    C = np.zeros((n, n))
    for a, b in zip(y, pred):
        C[a, b] += 1
    C = C / C.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = ax.imshow(C, cmap="Blues", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", color="white" if C[i, j] > 0.5 else "black", fontsize=9)
    labels = [PRETTY[s] for s in STRATEGIES]
    ax.set_xticks(range(n), labels, rotation=30, ha="right")
    ax.set_yticks(range(n), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.savefig(path)
    plt.close(fig)


def embedding_plot(Z, y, path, title):
    Z = Z - Z.mean(0)
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    P = Z @ Vt[:2].T
    var = S[:2] ** 2 / (S ** 2).sum()
    fig, ax = plt.subplots(figsize=(6.2, 5))
    markers = ["o", "s", "^", "D", "v"]
    for k, s in enumerate(STRATEGIES):
        m = y == k
        ax.scatter(*P[m].T, s=10, alpha=0.6, marker=markers[k], label=PRETTY[s])
    ax.set_xlabel(f"PC1 ({var[0]:.0%} var)")
    ax.set_ylabel(f"PC2 ({var[1]:.0%} var)")
    ax.set_title(title)
    ax.legend(markerscale=1.8, frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path)
    plt.close(fig)


def counter_bar_plot(rows, path):
    """rows: list of (name, metrics dict)"""
    names = [r[0] for r in rows]
    acc = [r[1]["best_response_acc"] for r in rows]
    reg = [r[1]["mean_regret"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = ["#bbbbbb" if ("baseline" in n.lower() or "oracle" in n.lower()) else "#4C72B0" for n in names]
    for ax, vals, lab, fmt in [(axes[0], acc, "Best-response accuracy (↑)", "{:.2f}"),
                               (axes[1], reg, "Mean regret vs. oracle (↓)", "{:.3f}")]:
        bars = ax.barh(names, vals, color=colors)
        for bar, v in zip(bars, vals):
            ax.text(v, bar.get_y() + bar.get_height() / 2, " " + fmt.format(v), va="center", fontsize=8)
        ax.set_title(lab)
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_yticklabels([])
    fig.suptitle("Counter-strategy: reading the opponent's geometry beats knowing their strategy label", y=1.02)
    fig.savefig(path)
    plt.close(fig)


def attribution_plot(graphs, qs, grads, chosen, path):
    n = len(graphs)
    fig, axes = plt.subplots(2, n, figsize=(5.2 * n, 6.6), gridspec_kw=dict(height_ratios=[3, 1.3]))
    for k in range(n):
        g, ax = graphs[k], axes[0, k]
        plot_graph(ax, g, show_vel=True, alpha_edges=0.2)
        pos = g.pos.numpy() * POS_SCALE
        G = grads[k].numpy()
        players = g.node_type.numpy() < T_BALL
        mag = np.linalg.norm(G[players], axis=1)
        Gs = G[players] / (mag.max() + 1e-9) * 12
        ax.quiver(*pos[players].T, *Gs.T, color="#C44E52", angles="xy", scale_units="xy", scale=1,
                  width=0.006, zorder=5)
        s_B = STRATEGIES[int(g.extra["s_B"])]
        ax.set_title(f"Opponent: {PRETTY[s_B]} → recommend {PRETTY[STRATEGIES[chosen[k]]]}")
        bx = axes[1, k]
        q, true = qs[k], g.extra["payoff"].numpy()
        xs = np.arange(len(STRATEGIES))
        bx.bar(xs - 0.2, q, 0.4, label="model Q", color="#4C72B0")
        bx.bar(xs + 0.2, true, 0.4, label="true payoff", color="#cccccc")
        bx.set_xticks(xs, [PRETTY[s].replace(" ", "\n") for s in STRATEGIES], fontsize=7)
        bx.axhline(0, color="black", lw=0.6)
        bx.spines[["top", "right"]].set_visible(False)
        if k == 0:
            bx.legend(fontsize=7, frameon=False)
    fig.suptitle("Red arrows: ∂Q/∂x for the recommended plan. Each opponent player is pushed toward "
                 "where they'd leave *more* space for us, i.e. the weakness being exploited "
                 "(team B shown in orange, B attacks right → left)", fontsize=10, y=1.0)
    fig.savefig(path)
    plt.close(fig)
