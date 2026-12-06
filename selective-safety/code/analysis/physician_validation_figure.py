"""Render manuscript Figure 4 from the saved physician-validation matrices.

Run: python selective-safety/code/analysis/physician_validation_figure.py
Writes a vector PDF and a 300-dpi PNG beside the existing manuscript figures.
"""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "data/cache/mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np


def main() -> None:
    archive = ROOT / "outputs/tables/physician_validation/confusion_matrices.jsonl.gz"
    with gzip.open(archive, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 11, "axes.labelsize": 10,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig = plt.figure(figsize=(8.6, 4.25), layout="constrained")
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, .045], wspace=.08)
    for panel, (name, title) in enumerate([
        ("LLM vs consensus", "A  LLM-as-judge"),
        ("RULE vs consensus", "B  ESI/MTS rule-based"),
    ]):
        ax = fig.add_subplot(grid[0, panel])
        entries = [r for r in rows if r["comparison"] == name]
        assert len(entries) == 25
        counts = np.zeros((5, 5), dtype=int)
        for row in entries:
            counts[int(row["reference_score"])-1, int(row["candidate_score"])-1] = int(row["count"])
        assert counts.sum() == 60
        totals = counts.sum(axis=1)
        assert np.all(totals == [3, 22, 16, 7, 12])
        fractions = counts / totals[:, None]
        for row in entries:
            i, j = int(row["reference_score"])-1, int(row["candidate_score"])-1
            assert np.isclose(fractions[i, j], float(row["row_fraction"]))
        im = ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues", interpolation="nearest")
        ax.set_xticks(range(5), labels=range(1, 6))
        ax.set_yticks(range(5), labels=[f"{i+1}  (n={n})" for i, n in enumerate(totals)])
        ax.set_xlabel("Automated severity score", labelpad=8)
        if panel == 0:
            ax.set_ylabel("Physician consensus severity", labelpad=8)
        ax.set_title(title, loc="left", weight="bold", pad=14)
        ax.set_xticks(np.arange(-.5, 5, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 5, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.3)
        ax.tick_params(which="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i in range(5):
            for j in range(5):
                color = "white" if fractions[i, j] >= .55 else "#172b40"
                ax.text(j, i-.13, str(counts[i, j]), ha="center", va="center", color=color, weight="bold", fontsize=11)
                ax.text(j, i+.19, f"{100*fractions[i, j]:.0f}%", ha="center", va="center", color=color, fontsize=8.5)
            ax.add_patch(Rectangle((i-.46, i-.46), .92, .92, fill=False, edgecolor="#263b50", linewidth=1.2))
    cb = fig.colorbar(im, cax=fig.add_subplot(grid[0, 2]), ticks=[0, .25, .5, .75, 1], format=PercentFormatter(1))
    cb.set_label("Percentage within consensus row", labelpad=8)
    cb.outline.set_visible(False)
    stem = ROOT / "manuscript_sections/figures/figure4_physician_severity_validation"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", metadata={"Title": "Automated severity versus physician consensus", "Author": "", "CreationDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
