"""Plot per-stage three-seed-mean TAGPoint contrasts."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "data" / "skill_level_multiseed" / "stage_seed_summary.csv"
STEM = HERE / "skill_level_stage_contrasts_multiseed"
TASK_NAMES = {"one_leg": "One-leg", "round_table": "Round table", "lamp": "Lamp"}


def main() -> None:
    with SOURCE.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    rates = {
        (row["task"], row["skill_state"], row["condition"]): 100 * float(row["seed_mean"])
        for row in rows
    }
    stages = []
    for row in rows:
        key = (row["task"], row["skill_state"])
        if row["skill_state"].endswith("-insert") or key in stages:
            continue
        stages.append(key)
    labels = [f"{TASK_NAMES[task]} / {stage}" for task, stage in stages]
    rgbd_delta = [rates[task, stage, "rgbd_colored_gp"] - rates[task, stage, "rgbd"] for task, stage in stages]
    gp_delta = [rates[task, stage, "rgbd_colored_gp"] - rates[task, stage, "rgbd_gp"] for task, stage in stages]

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.2,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 6.7,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.right": False,
        "axes.spines.top": False,
    })
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 5.7), sharey=True)
    y = list(range(len(stages)))
    for axis, values, title, color in (
        (axes[0], rgbd_delta, "a  TAGPoint − RGB-D", "#C65A46"),
        (axes[1], gp_delta, "b  TAGPoint − plain GP", "#477A9F"),
    ):
        axis.barh(y, values, color=color, height=0.72)
        axis.axvline(0, color="#42515A", linewidth=0.8)
        axis.grid(axis="x", color="#E7E7E7", linewidth=0.5)
        axis.set_axisbelow(True)
        axis.set_title(title, loc="left", fontsize=9)
        axis.set_xlabel("Three-seed mean difference (pp)")
        axis.set_xlim(-13, 17)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    figure.suptitle("Cascading success differences by complete skill stage", fontsize=10, y=0.995)
    figure.tight_layout(rect=[0, 0, 1, 0.97])
    for suffix, kwargs in ((".pdf", {}), (".svg", {}), (".png", {"dpi": 600})):
        figure.savefig(STEM.with_suffix(suffix), facecolor="white", **kwargs)
    plt.close(figure)


if __name__ == "__main__":
    main()
