"""Plot cascading Place completion and the two primary TAGPoint contrasts."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "data" / "skill_level_multiseed" / "place_steps.csv"
STEM = HERE / "skill_level_place_comparison_multiseed"
CONDITIONS = (
    ("rgbd", "RGB-D", "#8C8C8C"),
    ("rgbd_gp", "GP", "#477A9F"),
    ("rgbd_colored_gp", "TAGPoint", "#C65A46"),
)


def main() -> None:
    rows = list(csv.DictReader(SOURCE.open(newline="", encoding="utf-8")))
    labels = list(dict.fromkeys(row["stage_label"] for row in rows))
    rates = {
        (row["stage_label"], row["condition"]): float(row["skill_success_rate"])
        for row in rows
    }
    required = {(label, condition) for label in labels for condition, _, _ in CONDITIONS}
    if not required <= rates.keys():
        raise ValueError(f"Missing Place rows: {required - rates.keys()}")

    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.5, "axes.labelsize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "legend.frameon": False,
        "pdf.fonttype": 42, "svg.fonttype": "none", "axes.spines.right": False,
        "axes.spines.top": False, "axes.linewidth": 0.65,
    })
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.25), gridspec_kw={"width_ratios": [1.6, 1]})
    x = np.arange(len(labels))
    width = 0.24
    for index, (condition, name, color) in enumerate(CONDITIONS):
        values = [100 * rates[label, condition] for label in labels]
        left.bar(x + (index - 1) * width, values, width, label=name, color=color)
    left.set_ylabel("Conditional completion (%)")
    left.set_ylim(40, 103)
    left.set_xticks(x, ["One-leg\nleg", "Round\nleg", "Round\nbase", "Lamp\nbulb"])
    left.grid(axis="y", color="#E7E7E7", linewidth=0.5)
    left.set_axisbelow(True)
    left.set_title("a  Place completion", loc="left", fontsize=9)

    deltas = (
        ("rgbd", "TAGPoint − RGB-D", "#C65A46"),
        ("rgbd_gp", "TAGPoint − GP", "#477A9F"),
    )
    for index, (baseline, name, color) in enumerate(deltas):
        values = [100 * (rates[label, "rgbd_colored_gp"] - rates[label, baseline]) for label in labels]
        positions = x + (index - 0.5) * width
        right.bar(positions, values, width, label=name, color=color)
        for xpos, value in zip(positions, values):
            right.text(xpos, value + (0.35 if value >= 0 else -0.35), f"{value:+.1f}",
                       ha="center", va="bottom" if value >= 0 else "top", fontsize=6.2)
    right.axhline(0, color="#42515A", linewidth=0.8)
    right.set_ylabel("TAGPoint difference (pp)")
    right.set_ylim(-13, 8)
    right.set_xticks(x, ["1L", "RT-L", "RT-B", "Lamp"])
    right.grid(axis="y", color="#E7E7E7", linewidth=0.5)
    right.set_axisbelow(True)
    right.set_title("b  TAGPoint contrasts", loc="left", fontsize=9)

    handles, legend_labels = left.get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(0.55, 1.01), ncol=3)
    figure.tight_layout(rect=[0, 0, 1, 0.91])
    for suffix, kwargs in ((".pdf", {}), (".svg", {}), (".png", {"dpi": 600})):
        figure.savefig(STEM.with_suffix(suffix), facecolor="white", **kwargs)
    plt.close(figure)


if __name__ == "__main__":
    main()
