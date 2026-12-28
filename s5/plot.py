"""Figure 2: S5 accuracy against composition length, mean and standard error over seeds.

    python s5/plot.py [--results s5/results] [--out s5/results/s5_state_tracking.pdf]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from gen import CHANCE
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
TRAIN_END, MAX_LENGTH = 16, 64
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
DASHED = (0, (5, 3))
# (file prefix, label, color, marker, line). A teacher and its student share a color; the student is dashed.
SERIES = [
    ("transformer", "Transformer", BLUE, "D", "-"),
    ("transformer-x8", "Transformer x8", ORANGE, "^", "-"),
    ("lift_teacher-transformer-x8", "LIFT (Transformer x8 teacher)", ORANGE, "^", DASHED),
    ("lift-rnn", "LIFT-RNN", AQUA, "o", "-"),
    ("lift_teacher-lift-rnn", "LIFT (LIFT-RNN teacher)", AQUA, "o", DASHED),
]
TEXT, GRID, GREY = "#000000", "#e6e5e1", "#52514e"
PRINT_WIDTH, PRINT_HEIGHT = 2.53, 2.75  # inches on the page
FIG_WIDTH = 6.0
SCALE = FIG_WIDTH / PRINT_WIDTH  # one point on the page is SCALE points in the figure


def load_series(results: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    """(lengths, accuracy in % of shape (seeds, lengths)): train.py's accuracies, then eval.py's beyond them."""
    rows = []
    for f in sorted(results.glob(f"{name}_s[0-9]*.json")):
        long = f.with_suffix(".long.json")
        if f.name.endswith(".long.json") or not long.exists():
            continue
        acc = json.loads(f.read_text())["accuracy"] | json.loads(long.read_text())["accuracy"]
        rows.append({int(n): 100 * a for n, a in acc.items()})
    if not rows:
        raise SystemExit(f"no results for '{name}' in {results}; run run_paper.sh first")
    lengths = sorted(rows[0])
    return np.array(lengths), np.array([[r[n] for n in lengths] for r in rows])


def to_axis(n):
    """The x axis: linear up to N=16 on the left half, logarithmic from 16 to 64 on the right half."""
    n = np.asarray(n, float)
    log_part = 0.5 + 0.5 * np.log(n / TRAIN_END) / np.log(MAX_LENGTH / TRAIN_END)
    return np.where(n <= TRAIN_END, (n - 1) / (TRAIN_END - 1) * 0.5, log_part)


def smooth(x, y, points: int = 400):
    grid = np.linspace(x[0], x[-1], points)
    return grid, PchipInterpolator(x, y)(grid)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=HERE / "results")
    ap.add_argument("--out", type=Path, help="default: <results>/s5_state_tracking.pdf")
    args = ap.parse_args()
    out = args.out or args.results / "s5_state_tracking.pdf"

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, PRINT_HEIGHT * SCALE))
    note = dict(fontsize=8.5 * SCALE, color=TEXT, va="bottom")
    ax.axvline(0.5, color=GREY, lw=SCALE, ls=(0, (5, 4)), alpha=0.7, zorder=2.5)
    ax.text(0.0, 104, "training range", ha="left", **note)
    ax.text(1.0, 104, "extrapolation", ha="right", **note)
    ax.axhline(100 * CHANCE, color=GREY, lw=0.9 * SCALE, ls=":", zorder=2.5)
    ax.text(0.006, 100 * CHANCE + 2, "chance", ha="left", **note)

    for name, label, color, marker, line in SERIES:
        lengths, acc = load_series(args.results, name)
        mean = acc.mean(0)
        se = acc.std(0, ddof=1) / np.sqrt(len(acc)) if len(acc) > 1 else np.zeros_like(mean)
        x = to_axis(lengths)
        grid, curve = smooth(x, mean)
        low, high = smooth(x, mean - se)[1], smooth(x, mean + se)[1]
        ax.fill_between(grid, low.clip(0, 100), high.clip(0, 100), color=color, alpha=0.16, lw=0, zorder=2)
        ax.plot(grid, curve, color=color, lw=1.6 * SCALE, ls=line, zorder=3, label=label)
        ax.plot(x, mean, color=color, marker=marker, ms=3.6 * SCALE, lw=0, zorder=4)
        print(f"{label:30s} seeds={len(acc)} " + " ".join(f"N{n}={m:.1f}" for n, m in zip(lengths, mean)))

    ticks = [1, 4, 8, 16, 32, 64]
    ax.set_xticks(to_axis(ticks), [str(t) for t in ticks])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlim(-0.012, 1.012)
    ax.set_ylim(-2, 112)
    ax.set_xlabel("Composition length", fontsize=10 * SCALE, labelpad=2 * SCALE)
    ax.set_ylabel("Accuracy", fontsize=10 * SCALE, labelpad=2 * SCALE)
    ax.grid(True, color=GRID, lw=0.6 * SCALE, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set(color=GRID, linewidth=0.6 * SCALE)
    ax.tick_params(labelsize=9 * SCALE, pad=2 * SCALE, length=3 * SCALE, width=0.6 * SCALE)

    legend = fig.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        frameon=False,
        fontsize=9 * SCALE,
        handlelength=2.4,
        handletextpad=0.6,
        labelspacing=0.35,
        borderaxespad=0.0,
    )
    fig.canvas.draw()
    legend_height = legend.get_window_extent().transformed(fig.transFigure.inverted()).height
    fig.tight_layout(rect=(0, legend_height + 0.015, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
