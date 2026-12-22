"""SkillCorner figures shared by the repository gallery and optional PDF report."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

PAPER = "#fafbf6"
INK, MUTED = "#132f24", "#50665b"
GREEN, GOLD, GRID = "#006b53", "#bd562f", "#dbe5db"
COLORS = ["#117359", "#b44b28", "#3364c0", "#9252ae", "#008a98", "#bd3e73", "#a06a00", "#4f6480"]
HEAT = LinearSegmentedColormap.from_list("grass", ["#eef2e8", "#c6e5bc", "#75bc95", "#227f68", "#074537"])


def pretty(label):
    return label.replace("_", " ").capitalize()


def page(section, title, subtitle):
    fig = plt.figure(figsize=(12.8, 8), facecolor=PAPER)
    fig.text(.055, .937, "GNN TACTICS    /    SKILLCORNER", fontsize=10, weight="bold", color=GREEN)
    fig.text(.945, .937, section.upper(), fontsize=10, weight="bold", color=MUTED, ha="right")
    fig.text(.055, .85, title, fontsize=23, weight="bold", color=INK)
    fig.text(.055, .797, subtitle, fontsize=12, color=MUTED)
    return fig


def style(ax, grid="x"):
    ax.set_facecolor(PAPER)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, labelsize=10, colors=MUTED)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=.8)


def score_graph(models):
    best = models[0]
    fig = page("Model comparison", "How well does each model recognize the attack?",
               "Accuracy gives every window equal weight. Macro F1 gives every recorded phase equal weight.")
    ax = fig.add_axes([.236, .19, .676, .535])
    style(ax)
    y = np.arange(len(models))
    for field, color, marker in [("accuracy", GREEN, "o"), ("f1", GOLD, "D")]:
        values = np.array([m[field] for m in models])
        ax.scatter(values, y, s=90, color=color, marker=marker, zorder=3)
        for i, v in enumerate(values):
            right = (v >= models[i]["f1"]) if field == "accuracy" else (v > models[i]["accuracy"])
            ax.annotate(f"{v:.2%}", (v, i), xytext=(12 if right else -12, 0),
                        textcoords="offset points", ha="left" if right else "right",
                        va="center", weight="bold", size=11, color=color)
    for i, m in enumerate(models):
        ax.plot([m["accuracy"], m["f1"]], [i, i], color="#b5c6b7", lw=3, zorder=2)
    values = [m[k] for m in models for k in ("f1", "accuracy")]
    low, high = min(values), max(values)
    margin = max(.04, (high - low) * .21)
    ax.set_xlim(low - margin, high + margin)
    ax.set_ylim(len(y) - .5, -.5)
    ax.set_yticks(y, [m["title"] for m in models], fontsize=12, weight="bold", color=INK)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for x, text, color in [(.056, "●  Accuracy", GREEN), (.19, "◆  Macro F1", GOLD)]:
        fig.text(x, .737, text, fontsize=11, weight="bold", color=color)
    fig.text(.055, .09, f"Highest accuracy    {best['title']}    /    "
             f"{np.trace(best['confusion']):,} correct predictions out of {best['samples']:,}.",
             fontsize=11, weight="bold", color=GREEN)
    return fig


def grid_cells(ax, matrix, rows, cols, counts=None):
    style(ax, None)
    ax.imshow(matrix, vmin=0, vmax=1, cmap=HEAT, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(cols)), cols, fontsize=10, color=INK)
    ax.set_yticks(range(len(rows)), rows, fontsize=10, color=INK)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(.5, len(rows)), minor=True)
    ax.tick_params(which="minor", length=0)
    ax.grid(which="minor", color=PAPER, linewidth=2)
    for (i, j), v in np.ndenumerate(matrix):
        color = "#ffffff" if v > .63 else INK
        value = f"{v:.1%}" if np.isfinite(v) else "N/A"
        if counts is None:
            ax.text(j, i, value, ha="center", va="center", color=color, fontsize=11, weight="bold")
        else:
            ax.text(j, i - .16, value, ha="center", va="center", color=color, fontsize=10, weight="bold")
            ax.text(j, i + .19, f"{counts[i, j]:,}", ha="center", va="center", color=color, fontsize=8.5)


def phase_scores(models, labels, counts):
    values = np.array([[m["classes"][label]["f1"] for label in labels] for m in models])
    values[:, counts == 0] = np.nan
    fig = page("Phase comparison", "F1 by model and attacking phase",
               "A darker square means a higher F1 score. The number under each phase is its test window count.")
    ax = fig.add_axes([.218, .18, .73, .49])
    grid_cells(ax, values, [m["title"] for m in models],
               [f"{pretty(label)}\n{n:,}" for label, n in zip(labels, counts)])
    means = np.nansum(values, axis=0) / len(models)
    hardest = np.argmin(np.where(counts > 0, means, np.inf))
    fig.text(.055, .099, f"Lowest average F1    {pretty(labels[hardest])}    /    "
             f"{means[hardest]:.1%} across {len(models)} models.", fontsize=11, color=GREEN, weight="bold")
    return fig


def distribution(labels, counts):
    fig = page("Class distribution", "Which phases appear most often?",
               "Each bar counts non-overlapping test windows, grouped by the recorded phase at the final sample.")
    order = np.argsort(-counts, kind="stable")
    ax = fig.add_axes([.183, .185, .74, .54])
    style(ax)
    ax.barh(range(len(labels)), counts[order], height=.6, color=GREEN)
    ax.set_yticks(range(len(labels)), [pretty(labels[i]) for i in order], fontsize=11, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, counts.max() * 1.31)
    ax.xaxis.set_major_formatter("{x:,.0f}")
    ax.set_xlabel("Test windows", labelpad=8, color=MUTED)
    for j, i in enumerate(order):
        ax.text(counts[i] + counts.max() * .024, j, f"{counts[i]:,}   ({counts[i]/counts.sum():.1%})",
                va="center", fontsize=10.5, weight="bold", color=INK)
    return fig


def confusion(model, labels):
    matrix = np.array(model["confusion"])
    totals = matrix.sum(axis=1, keepdims=True)
    rates = np.divide(matrix, totals, out=np.full(matrix.shape, np.nan), where=totals > 0)
    fig = page("Confusion matrix", model["title"] + "   /   Recorded vs predicted phase",
               "Rows are ground truth. Columns are predictions. Each cell shows the row percentage and window count.")
    ax = fig.add_axes([.187, .153, .76, .545])
    names = list(map(pretty, labels))
    grid_cells(ax, rates, names, names, matrix)
    fig.text(.055, .089, f"Diagonal cells show recall for each phase.     Accuracy  {model['accuracy']:.2%}"
             f"      Macro F1  {model['f1']:.2%}", color=GREEN, fontsize=11, weight="bold")
    return fig

def confidence_histograms(models, truth, outputs):
    fig = page("Confidence histograms", "How confident are the models when they miss?",
               "Each bar covers five percentage points of top-class probability. The vertical scale is shared.")
    fig.text(.056, .73, "■  Correct", color=GREEN, weight="bold", fontsize=11)
    fig.text(.183, .73, "■  Incorrect", color=GOLD, weight="bold", fontsize=11)
    cols = min(3, len(models))
    rows = (len(models) + cols - 1) // cols
    axes = fig.subplots(rows, cols, sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=.102, right=.954, bottom=.171, top=.65, hspace=.5, wspace=.16)
    for ax, key in zip(axes.flat, models):
        view = outputs[key]
        correct = view["predicted"] == truth
        conf = view["confidence"]
        style(ax, "y")
        ax.hist([conf[correct], conf[~correct]], bins=np.linspace(0, 1, 21),
                stacked=True, color=[GREEN, GOLD], rwidth=.91)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, .25, .5, .75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(labelsize=9, pad=5)
        ax.set_title(models[key]["title"], loc="left", pad=9, weight="bold", size=11, color=INK)
    for ax in list(axes.flat)[len(models):]:
        ax.set_visible(False)
    fig.text(.04, .405, "Test windows", rotation=90, va="center", color=MUTED, size=11)
    fig.text(.53, .095, "Confidence in the top prediction", ha="center", color=MUTED, size=11)
    return fig


def embedding(model, view, labels, truth):
    points, variance = view["coordinates"], view["explained"]
    fig = page("Principal component analysis", model["title"] + "   /   Learned representations",
               f"Each point is a test window colored by ground truth. Two axes retain {variance.sum():.1%} "
               f"of variance in {view['width']} features.")
    ax = fig.add_axes([.085, .185, .434, .515])
    style(ax, "both")
    ax.set_xlabel(f"PC1   ({variance[0]:.1%})", labelpad=7, color=MUTED, size=11)
    ax.set_ylabel(f"PC2   ({variance[1]:.1%})", labelpad=7, color=MUTED, size=11)
    order = np.random.default_rng(42).permutation(len(points))
    ax.scatter(*points[order].T, s=8, alpha=.47, c=np.array(COLORS)[truth[order]], lw=0)
    ax.set_title("All phases", loc="left", size=11, color=INK, pad=10, weight="bold")
    for i, label in enumerate(labels):
        row, col = divmod(i, 2)
        detail = fig.add_axes([.568 + col * .204, .61 - row * .153, .17, .108])
        detail.set_facecolor("#edf1e9")
        detail.spines[:].set_visible(False)
        detail.set_xticks([])
        detail.set_yticks([])
        detail.scatter(*points.T, color="#cdd7cc", s=1, alpha=.38, lw=0)
        subset = points[truth == i]
        detail.scatter(*subset.T, color=COLORS[i], s=4, alpha=.65, lw=0)
        detail.set_xlim(ax.get_xlim())
        detail.set_ylim(ax.get_ylim())
        detail.set_title(f"{pretty(label)}   ({len(subset):,})", color=COLORS[i], loc="left",
                         fontsize=9, weight="bold", pad=3)
    fig.text(.055, .087, "PCA is fitted separately for each model. Axis positions are comparable only within the same page.",
             size=10.3, color=MUTED)
    return fig


def pitch_examples(model, view, test, truth, labels):
    with matplotlib.rc_context():
        from .viz import draw_pitch

    predicted = view["predicted"]
    cm = np.array(model["confusion"])
    support = cm.sum(axis=1)
    candidates = np.flatnonzero((cm.diagonal() > 0) & (cm.diagonal() < support))
    if not len(candidates):
        return None
    index = candidates[np.argmin(cm.diagonal()[candidates] / support[candidates])]
    fig = page("Pitch graphs", f"{model['title']}   /   Two views of {pretty(labels[index]).lower()}",
               "Both windows have the same recorded phase. Edges link nearby players and the ball at the last sample.")
    for x, text, color in [(.055, "●  In possession", GREEN), (.242, "●  Defending", GOLD), (.403, "●  Ball", INK)]:
        fig.text(x, .714, text, fontsize=11, color=color, weight="bold")
    for side, correct in enumerate([True, False]):
        eligible = np.flatnonzero((truth == index) & ((predicted == truth) == correct))
        row = eligible[np.argsort(view["confidence"][eligible])[len(eligible) // 2]]
        x = .055 + .46 * side
        pos = test["frames"][row, -1, :, :2]
        codes = test["edges"][row, -1]
        ax = fig.add_axes([x - .012, .195, .455, .5])
        draw_pitch(ax, line="#9eb49c", grass="#eef3e8")
        for code in codes[codes > 0]:
            pair = pos[[code // 25, code % 25]]
            ax.plot(*pair.T, color="#809688", alpha=.72, lw=.85)
        for sl, color in [(slice(0, 11), GREEN), (slice(11, 22), GOLD)]:
            ax.scatter(*pos[sl].T, s=87, c=color, edgecolor=PAPER, linewidth=1, zorder=3)
        ax.scatter(*pos[22], s=70, c=INK, edgecolor="white", linewidth=1.3, zorder=4)
        status = "Correct" if correct else "Incorrect"
        fig.text(x, .196, f"{status}    /    {pretty(labels[predicted[row]])}   {view['confidence'][row]:.1%}",
                 weight="bold", color=GREEN if correct else GOLD, fontsize=13)
        fig.text(x, .152, f"Match {test['match'][row]}    ·    {test['clock'][row]}    ·    Attack to the right",
                 fontsize=10, color=MUTED)
    fig.text(.055, .085, "Examples use the middle confidence rank in each group for the lowest-recall phase with both outcomes.",
             color=MUTED, fontsize=10.3)
    return fig


def write_pdf(paths, destination):
    from reportlab.pdfgen import canvas
    document = canvas.Canvas(str(destination), pagesize=(921.6, 576))
    document.setTitle("GNN Tactics | SkillCorner test results")
    for i, (name, path) in enumerate(paths):
        document.bookmarkPage(str(i))
        document.addOutlineEntry(name, str(i))
        document.drawImage(str(path), 0, 0, width=921.6, height=576)
        document.showPage()
    document.save()


def render(report, data, output: Path, pdf=False):
    output.mkdir(exist_ok=True, parents=True)
    labels = report["labels"]
    models = dict(sorted(report["models"].items(), key=lambda item: -item[1]["accuracy"]))
    scores = list(models.values())
    counts = np.sum(scores[0]["confusion"], axis=1)
    for m in scores:
        if not np.array_equal(np.sum(m["confusion"], axis=1), counts) or m["samples"] != counts.sum():
            raise ValueError("Model confusion matrices must describe the same test population.")
    pages = []

    def save(stem, title, fig):
        if fig is None:
            return
        path = output / (stem + ".png")
        fig.text(.055, .033, f"SkillCorner Open Data    /    {counts.sum():,} test windows    /    "
                 f"{len(report['splits']['test'])} held-out matches", color=MUTED, fontsize=9)
        fig.text(.945, .033, f"GNN Tactics     {len(pages) + 1:02}", color=MUTED, fontsize=9, ha="right")
        with matplotlib.rc_context({"savefig.bbox": None}):
            fig.savefig(path, dpi=160)
        plt.close(fig)
        pages.append((title, path))

    save("model_scores", "Model comparison", score_graph(scores))
    save("phase_support", "Test window counts", distribution(labels, counts))
    save("phase_f1", "F1 by phase", phase_scores(scores, labels, counts))
    if data is not None:
        test, truth, outputs = data
        save("confidence", "Confidence histograms", confidence_histograms(models, truth, outputs))
        best = next(iter(models))
        save("pitch_graphs", "Pitch graphs", pitch_examples(models[best], outputs[best], test, truth, labels))
    for key, score in models.items():
        save("confusion_" + key, score["title"] + " - Confusion matrix", confusion(score, labels))
        if data is not None:
            save("pca_" + key, score["title"] + " - PCA", embedding(score, outputs[key], labels, truth))
    if pdf:
        write_pdf(pages, output / ("summary.pdf" if data is None else "skillcorner-results.pdf"))
    print(f"Saved {len(pages)} figures in {output}")
