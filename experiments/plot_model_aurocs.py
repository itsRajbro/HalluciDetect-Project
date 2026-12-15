"""Plot saved test AUROCs for SE, SEP, and fusion.

Reads results/fusion/se-sep.json and writes a grouped comparison with 95%
bootstrap confidence intervals to results/figures/auroc_all_models.png.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "results" / "fusion" / "se-sep.json"
DEFAULT_OUTPUT = ROOT / "results" / "figures" / "auroc_all_models.png"
MODELS = [("SE", "se"), ("SEP", "sep"), ("SE + SEP\nFusion", "hybrid")]
EVALUATIONS = [
    ("test", "Full held-out test (n=2,000)", -0.18, "#176b55"),
    ("length_controlled", "Length-controlled (n=274)", 0.18, "#d49a3a"),
]


def make_plot(data: dict, output: Path) -> None:
    metrics = data["analysis"]["metrics"]
    x = np.arange(len(MODELS))
    fig, ax = plt.subplots(figsize=(10, 5.2))

    for split, label, offset, color in EVALUATIONS:
        estimates, lower, upper = [], [], []
        for _, detector in MODELS:
            metric = metrics[split][detector]["auroc"]
            estimates.append(metric["estimate"])
            lower.append(metric["estimate"] - metric["lo"])
            upper.append(metric["hi"] - metric["estimate"])

        positions = x + offset
        bars = ax.bar(positions, estimates, width=0.34, color=color, label=label,
                      edgecolor="white", zorder=2)
        ax.errorbar(positions, estimates, yerr=np.array([lower, upper]), fmt="none",
                    ecolor="#26312e", capsize=3, linewidth=1, zorder=3)
        for bar, estimate, high in zip(bars, estimates, upper):
            ax.text(bar.get_x() + bar.get_width() / 2, estimate + high + 0.012,
                    f"{estimate:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x, [label for label, _ in MODELS])
    ax.set_ylim(0, 1.10)
    ax.set_ylabel("AUROC")
    ax.set_title("HalluciDetect model AUROC comparison")
    ax.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help="Saved fusion evaluation JSON")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Output PNG path")
    args = parser.parse_args()

    with args.input.open(encoding="utf-8") as source:
        data = json.load(source)
    make_plot(data, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
