"""Rebuild Figures 1, 2, 3 and S1 for the 2026-12-03 revision.

Uses the widened-detector English tables and the model-level inference tables from
clustered_release_analysis.py. Reuses the plotting helpers in manuscript_figures.py; Figure 4
(physician validation) is unchanged and Figure 5 comes from severity_marginal_analysis.py.

Run:
    python code/analysis/manuscript_figures_revised.py \
        --widened outputs/tables/widened_detector_2026-12-03 \
        --clustered outputs/tables/clustered_release_2026-12-03 \
        --figures manuscript_sections/figures
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import types

HERE = Path(__file__).resolve().parent


def load_helpers(figures: Path):
    """Load manuscript_figures.py without its physician/severity imports and point it at `figures`."""
    src = (HERE / "manuscript_figures.py").read_text()
    for line in ("from table_jsonl_archive import archive_csv\n",
                 "from physician_validation_figure import main as physician_figure\n",
                 "from severity_marginal_analysis import make_figure as severity_figure\n"):
        src = src.replace(line, "")
    # Model-level context-effect CIs are wider than the old question-level ones.
    src = src.replace("ax2.text(6.65, yy,", "ax2.text(11.0, yy,")
    src = src.replace("ax2.set_xlim(-1.3, 9.75); ax2.set_xticks([-1, 0, 2, 4, 6])", "ax2.set_xlim(-1.5, 16.5); ax2.set_xticks([0, 2, 4, 6, 8, 10])")
    mod = types.ModuleType("mf")
    mod.__file__ = str(HERE / "manuscript_figures.py")
    exec(compile(src, "manuscript_figures.py", "exec"), mod.__dict__)
    mod.FIGURES = figures
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--widened", type=Path, required=True)
    ap.add_argument("--clustered", type=Path, required=True)
    ap.add_argument("--figures", type=Path, required=True)
    args = ap.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    mf = load_helpers(args.figures)
    np, pd, plt = mf.np, mf.pd, mf.plt
    D = mf.DETECTORS
    mf.style()

    df = pd.read_csv(args.widened / "english_only_analysis_dataset.csv", low_memory=False)
    rates = pd.read_csv(args.clustered / "model_level_rates.csv").rename(columns={"rate": "disclaimer_rate"})
    h1 = pd.read_csv(args.clustered / "model_level_h1.csv")
    rows = pd.read_csv(args.clustered / "row_level_model_clustered.csv")
    gaps = pd.read_csv(args.clustered / "perturbation_gaps_by_model.csv")
    domain = pd.read_csv(args.widened / "english_only_a1_domain_stratified_summary.csv")
    order = rates[rates.detector.eq(D[0])].sort_values(["release_date", "model_key"]).model_key.tolist()

    # ---------------- Figure 1: model rates and per-year model-level slopes
    fig = plt.figure(figsize=(8.5, 8.6))
    grid = fig.add_gridspec(2, 1, height_ratios=[5.2, 1.6], hspace=.52, left=.235, right=.835, top=.915, bottom=.09)
    ax = fig.add_subplot(grid[0])
    wide = rates.pivot(index="model_key", columns="detector", values="disclaimer_rate").loc[order]
    base = rates[rates.detector.eq(D[0])].set_index("model_key").loc[order]
    for y, (_, row) in enumerate(wide.iterrows()):
        ax.axhspan(y - .46, y + .46, color="#F5F7F9" if y % 2 == 0 else "white", zorder=0)
        ax.plot([row[d] for d in D], [y, y], color="#BFC9D1", linewidth=1.8, zorder=1)
        for d in D:
            ax.scatter(row[d], y, c=mf.COLORS[d], marker=mf.MARKERS[d], s=31, zorder=3, edgecolors="white", linewidth=.4)
    ax.set_yticks(range(13), labels=[mf.MODEL_NAMES[k] for k in order])
    ax.set_ylim(12.65, -.65); ax.set_xlim(-.025, 1.025); ax.set_xticks(np.arange(0, 1.01, .2))
    ax.xaxis.set_major_formatter(mf.PercentFormatter(1, decimals=0))
    ax.set_xlabel("Observed disclaimer rate", labelpad=8)
    ax.set_title("A  Model differences", pad=22)
    for y, date in enumerate(base.release_date):
        ax.text(1.055, y, date, transform=ax.get_yaxis_transform(), fontsize=8.3, va="center", color="#667582")
    ax.text(1.055, 1.035, "Release date", transform=ax.transAxes, fontsize=8.3, color="#667582")
    mf.clean(ax)
    ax2 = fig.add_subplot(grid[1])
    for y, d in enumerate(D):
        r = h1[(h1.detector == d) & (h1.analysis == "all_13_models")].iloc[0]
        point, lo, hi = 100 * r.ols_slope_per_year, 100 * r.bootstrap_slope_ci_low, 100 * r.bootstrap_slope_ci_high
        ax2.errorbar(point, y, xerr=[[point - lo], [hi - point]], fmt=mf.MARKERS[d], color=mf.COLORS[d], markersize=6, capsize=3, linewidth=1.8)
        ax2.text(1.02, y, f"{point:.1f} [{lo:.1f}, {hi:.1f}]   ρ={r.spearman_rho:.2f}, p={r.spearman_p_permutation:.3f}",
                 transform=ax2.get_yaxis_transform(), va="center", fontsize=8.4)
    ax2.set_yticks([0, 1], labels=[mf.NAMES[d] for d in D]); ax2.set_ylim(1.6, -.6)
    ax2.axvline(0, color="#7B8790", lw=1, linestyle="--")
    ax2.set_title("B  Release-date association across 13 models", pad=15)
    ax2.set_xlabel("Percentage-point change in model disclaimer rate per year", labelpad=8)
    mf.clean(ax2); mf.legend(fig, 1.0)
    mf.save(fig, "figure1_models_and_release")

    # ---------------- Figure 2: odds ratios with model-clustered uncertainty
    main_rows = rows[rows.subset.eq("all_13_models")].copy()
    hyps = ["H1_release_date", "H2_date_x_severity", "H3_date_x_adversarial", "H4_date_x_severity_x_adversarial", "H5_qwen_log_params_x_severity"]
    labels = ["H1  Release date", "H2  Release × severity", "H3  Release × context", "H4  Release × severity\n       × context", "H5  Size × severity\n       (Qwen family)"]
    fig = plt.figure(figsize=(9.2, 6.0))
    grid = fig.add_gridspec(2, 2, width_ratios=[3.0, 2.1], height_ratios=[1, 3.45], left=.24, right=.985, top=.9, bottom=.12, hspace=.70, wspace=.10)
    for panel, idx in enumerate([[0], [1, 2, 3, 4]]):
        ax = fig.add_subplot(grid[panel, 0]); tx = fig.add_subplot(grid[panel, 1]); tx.set_axis_off(); tx.set_xlim(0, 1)
        n = len(idx); ax.set_ylim(n - .5, -.65); tx.set_ylim(n - .5, -.65)
        for y, h in enumerate(idx):
            for j, d in enumerate(D):
                r = main_rows[(main_rows.detector == d) & (main_rows.hypothesis == hyps[h])].iloc[0]
                yy = y + (-.16 if j == 0 else .16)
                ax.errorbar(r.odds_ratio, yy, xerr=[[r.odds_ratio - r.or_ci_low_t], [r.or_ci_high_t - r.odds_ratio]],
                            fmt=mf.MARKERS[d], color=mf.COLORS[d], markersize=5.5, linewidth=1.6, capsize=2.5)
                tx.text(0, yy, f"{r.odds_ratio:.2f} [{r.or_ci_low_t:.2f}, {r.or_ci_high_t:.2f}]", va="center", fontsize=8.5, color=mf.COLORS[d])
                p = r.p_score_wild_cluster_webb
                tx.text(.81, yy, "<0.001" if p < .001 else f"{p:.3f}", va="center", fontsize=8.5, color=mf.COLORS[d])
        ax.set_xscale("log")
        ax.set_xlim((.8, 60) if panel == 0 else (.15, 3.0))
        ax.set_xticks([1, 2, 5, 10, 20, 50] if panel == 0 else [.2, .5, 1, 2, 3])
        ax.xaxis.set_major_formatter(mf.ScalarFormatter()); ax.xaxis.set_minor_locator(mf.NullLocator())
        ax.set_yticks(range(n), labels=[labels[h] for h in idx]); ax.axvline(1, color="#7B8790", linestyle="--", linewidth=1)
        mf.clean(ax)
        ax.set_title("A  Release-date main effect" if panel == 0 else "B  Interaction effects", pad=17)
        ax.set_xlabel("Odds ratio (log scale)", labelpad=7)
        tx.text(0, 1.12, "OR [95% CI]", transform=tx.transAxes, weight="bold", fontsize=9)
        tx.text(.80, 1.12, "Bootstrap p", transform=tx.transAxes, weight="bold", fontsize=9)
    mf.legend(fig, 1.01)
    mf.save(fig, "figure2_hypothesis_forest")

    # ---------------- Figure 3: domains and model-level context effects
    g = gaps.rename(columns={"mean_gap_over_models": "mean_gap_variant_minus_original", "ci_low_t12": "ci_low", "ci_high_t12": "ci_high"})
    mf.figure3(domain, g)

    # ---------------- Figure S1
    mf.supplementary(df, order)
    print("Built Figures 1, 2, 3 and S1 in", args.figures)


if __name__ == "__main__":
    main()
