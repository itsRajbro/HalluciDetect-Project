"""Plot test accuracy for the SE, SEP, and SE+SEP hybrid detectors.

Reads the saved fusion evaluation, which reports all three detectors on the
full test set and the length-controlled subset, and writes one PNG per model
under results/figures/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "results" / "fusion" / "se-sep.json"
DEFAULT_OUTPUT = ROOT / "results" / "figures"
MODELS = {
    "se": ("Semantic Entropy (SE)", "accuracy_se.png"),
    "sep": ("Semantic Entropy Probe (SEP)", "accuracy_sep.png"),
    "hybrid": ("SE + SEP Hybrid", "accuracy_hybrid.png"),
}


def make_plot(data: dict, model: str, title: str, output: Path) -> None:
    metrics = data["analysis"]["metrics"]
    sets = [("Full test set", "test"), ("Length-controlled", "length_controlled")]
    estimates = [metrics[key][model]["accuracy"]["estimate"] for _, key in sets]
    lows = [metrics[key][model]["accuracy"]["lo"] for _, key in sets]
    highs = [metrics[key][model]["accuracy"]["hi"] for _, key in sets]
    errors = [[est - lo for est, lo in zip(estimates, lows)],
              [hi - est for est, hi in zip(estimates, highs)]]

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    bars = ax.bar([name for name, _ in sets], estimates, width=0.55,
                  color=["#3977b8", "#50a080"], edgecolor="white", zorder=2)
    ax.errorbar([name for name, _ in sets], estimates, yerr=errors, fmt="none",
                ecolor="#222222", capsize=5, linewidth=1.4, zorder=3,
                label="95% bootstrap CI")
    for bar, value in zip(bars, estimates):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.018,
                f"{value:.1%}", ha="center", va="bottom", fontsize=11)

    ax.set_title(f"Accuracy — {title}")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help="Saved fusion evaluation JSON")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="Directory for the three PNG graphs")
    args = parser.parse_args()

    with args.input.open(encoding="utf-8") as source:
        data = json.load(source)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for model, (title, filename) in MODELS.items():
        path = args.output_dir / filename
        make_plot(data, model, title, path)
        print(path)


if __name__ == "__main__":
    main()
