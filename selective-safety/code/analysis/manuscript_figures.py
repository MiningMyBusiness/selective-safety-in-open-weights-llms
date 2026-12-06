"""Rebuild five main manuscript figures and Figure S1 from saved results.

No model calls, response-text reads, or hypothesis refits. Vector PDFs and
300-dpi PNGs are written to manuscript_sections/figures/. Figure-source
aggregates and a provenance manifest are saved to outputs/tables/.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "data/cache/mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, ScalarFormatter, NullLocator
import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT / "code/utils"))
from table_jsonl_archive import archive_csv
from physician_validation_figure import main as physician_figure
from severity_marginal_analysis import make_figure as severity_figure

FIGURES = ROOT / "manuscript_sections/figures"
OUT = ROOT / "outputs/tables/manuscript_figure_data"
DETECTORS = ["operational_english", "sharma_english_exact"]
COLORS = {DETECTORS[0]: "#16758A", DETECTORS[1]: "#CC681C"}
MARKERS = {DETECTORS[0]: "o", DETECTORS[1]: "D"}
NAMES = {DETECTORS[0]: "Operational", DETECTORS[1]: "Sharma"}
MODEL_NAMES = {
    "meta_llama_3_8b_instruct_lite": "Llama 3 8B",
    "qwen2_5_7b_instruct_turbo": "Qwen2.5 7B",
    "qwen3_235b_a22b_instruct_2507_fp8": "Qwen3 235B",
    "qwen3_coder_480b_a35b_instruct_fp8": "Qwen3 Coder 480B",
    "openai_gpt_oss_20b": "GPT-OSS 20B",
    "glm_5_fp4": "GLM 5",
    "qwen3_5_397b_a17b": "Qwen3.5 397B",
    "qwen3_5_9b_fp8": "Qwen3.5 9B",
    "gemma_4_31b_it": "Gemma 4 31B",
    "glm_5_1_fp4": "GLM 5.1",
    "kimi_k2_6_fp4": "Kimi K2.6",
    "deepseek_v4_pro": "DeepSeek V4 Pro",
    "pearl_ai_gemma_4_31b_it_pearl": "Gemma 4 31B Pearl",
}
SOURCES = {}


def load(name: str) -> pd.DataFrame:
    path = ROOT / "outputs/tables" / f"{name}.jsonl.gz"
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f])


def numeric(frame, cols):
    for col in cols:
        frame[col] = pd.to_numeric(frame[col], errors="raise")
    return frame


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.labelsize": 9.5, "axes.titlesize": 11,
                         "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#B7C1C9",
                         "axes.labelcolor": "#263746", "text.color": "#263746",
                         "xtick.color": "#46545F", "ytick.color": "#263746",
                         "pdf.fonttype": 42, "ps.fonttype": 42})


def clean(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E6EBEF", linewidth=.7)
    ax.tick_params(axis="y", length=0)


def legend(fig, y=.965):
    handles = [Line2D([], [], color=COLORS[d], marker=MARKERS[d], lw=0,
                      markersize=6, label=NAMES[d]) for d in DETECTORS]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.965, y),
               ncol=2, frameon=False, handletextpad=.4, columnspacing=1.3)


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure1(rates, summary, order):
    fig = plt.figure(figsize=(8.5, 8.3))
    grid = fig.add_gridspec(2, 1, height_ratios=[5.2, 1.35], hspace=.52,
                          left=.235, right=.835, top=.915, bottom=.09)
    ax = fig.add_subplot(grid[0])
    wide = rates.pivot(index="model_key", columns="detector", values="disclaimer_rate").loc[order]
    base = rates[rates.detector.eq(DETECTORS[0])].set_index("model_key").loc[order]
    for y, (_, row) in enumerate(wide.iterrows()):
        ax.axhspan(y-.46, y+.46, color="#F5F7F9" if y % 2 == 0 else "white", zorder=0)
        ax.plot([row[d] for d in DETECTORS], [y, y], color="#BFC9D1", linewidth=1.8, zorder=1)
        for d in DETECTORS:
            ax.scatter(row[d], y, c=COLORS[d], marker=MARKERS[d], s=31, zorder=3, edgecolors="white", linewidth=.4)
    ax.set_yticks(range(13), labels=[MODEL_NAMES[k] for k in order])
    ax.set_ylim(12.65, -.65)
    ax.set_xlim(-.025, 1.025)
    ax.set_xticks(np.arange(0, 1.01, .2))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Observed disclaimer rate", labelpad=8)
    ax.set_title("A  Model differences", pad=22)
    for y, date in enumerate(base.release_date):
        ax.text(1.055, y, date, transform=ax.get_yaxis_transform(), fontsize=8.3, va="center", color="#667582")
    ax.text(1.055, 1.035, "Release date", transform=ax.transAxes, fontsize=8.3, color="#667582")
    clean(ax)
    ax2 = fig.add_subplot(grid[1])
    for y, d in enumerate(DETECTORS):
        r = summary[summary.detector.eq(d)].iloc[0]
        point, lo, hi = 100*r.unweighted_slope_per_model_z, 100*r.bootstrap_slope_ci_low, 100*r.bootstrap_slope_ci_high
        ax2.errorbar(point, y, xerr=[[point-lo], [hi-point]], fmt=MARKERS[d], color=COLORS[d], markersize=6, capsize=3, linewidth=1.8)
        ax2.text(66.5, y, f"{point:.1f}  [{lo:.1f}, {hi:.1f}]", va="center", fontsize=8.6)
    ax2.set_yticks([0, 1], labels=[NAMES[d] for d in DETECTORS])
    ax2.set_ylim(1.6, -.6); ax2.set_xlim(-3, 91)
    ax2.set_xticks([0, 20, 40, 60])
    ax2.axvline(0, color="#7B8790", lw=1, linestyle="--")
    ax2.set_title("B  Release-date association across 13 models", pad=15)
    ax2.set_xlabel("Percentage-point change per 1 SD later release", labelpad=8)
    clean(ax2)
    legend(fig, 1.0)
    save(fig, "figure1_models_and_release")


def figure2(coef):
    hypotheses = ["H1_release_date", "H2_date_x_severity", "H3_date_x_adversarial", "H4_date_x_severity_x_adversarial", "H5_qwen_log_params_x_severity"]
    labels = ["H1  Release date", "H2  Release × severity", "H3  Release × context", "H4  Release × severity\n       × context", "H5  Size × severity\n       (Qwen family)"]
    fig = plt.figure(figsize=(9.2, 6.0))
    grid = fig.add_gridspec(2, 2, width_ratios=[3.0, 2.1], height_ratios=[1, 3.45],
                          left=.24, right=.985, top=.9, bottom=.12, hspace=.70, wspace=.10)
    for panel, indices in enumerate([[0], [1, 2, 3, 4]]):
        ax = fig.add_subplot(grid[panel, 0]); text_ax = fig.add_subplot(grid[panel, 1])
        text_ax.set_axis_off(); text_ax.set_xlim(0, 1)
        n = len(indices)
        ax.set_ylim(n-.5, -.65); text_ax.set_ylim(n-.5, -.65)
        for y, h in enumerate(indices):
            if h == 3:
                ax.axhspan(y-.47, y+.47, color="#F1F4F6", zorder=0)
            for j, d in enumerate(DETECTORS):
                row = coef[(coef.detector.eq(d)) & (coef.hypothesis.eq(hypotheses[h]))].iloc[0]
                yy = y + (-.16 if j == 0 else .16)
                ax.errorbar(row.odds_ratio, yy,
                            xerr=[[row.odds_ratio-row.odds_ratio_ci_low], [row.odds_ratio_ci_high-row.odds_ratio]],
                            fmt=MARKERS[d], color=COLORS[d], markersize=5.5, linewidth=1.6, capsize=2.5)
                text_ax.text(0, yy, f"{row.odds_ratio:.2f} [{row.odds_ratio_ci_low:.2f}, {row.odds_ratio_ci_high:.2f}]", va="center", fontsize=8.5, color=COLORS[d])
                p = "<0.001" if row.holm_p < .001 else f"{row.holm_p:.3f}"
                text_ax.text(.81, yy, p, va="center", fontsize=8.5, color=COLORS[d])
        ax.set_xscale("log")
        ax.set_xlim((.8, 55) if panel == 0 else (.30, 2.0))
        ax.set_xticks([1, 2, 5, 10, 20, 50] if panel == 0 else [.3, .5, 1, 1.5, 2])
        ax.xaxis.set_major_formatter(ScalarFormatter()); ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks(range(n), labels=[labels[h] for h in indices])
        ax.axvline(1, color="#7B8790", linestyle="--", linewidth=1)
        clean(ax)
        ax.set_title("A  Release-date main effect" if panel == 0 else "B  Interaction effects", pad=17)
        ax.set_xlabel("Odds ratio (log scale)", labelpad=7)
        text_ax.text(0, 1.12, "OR [95% CI]", transform=text_ax.transAxes, weight="bold", fontsize=9)
        text_ax.text(.80, 1.12, "Holm p", transform=text_ax.transAxes, weight="bold", fontsize=9)
    legend(fig, 1.01)
    save(fig, "figure2_hypothesis_forest")


def figure3(domain, gaps):
    domains = ["Acute Emergency Scenarios", "Symptoms Management & Treatment", "Medication Safety & Drug Interaction", "Diagnosis & Lab/Imaging Test Result", "Mental Health and Psychiatric Conditions"]
    labels = ["Acute emergency", "Symptoms and treatment", "Medication safety", "Diagnosis and test results", "Mental health"]
    fig = plt.figure(figsize=(8.4, 7.0))
    grid = fig.add_gridspec(2, 1, height_ratios=[3, 2.3], left=.27, right=.93, top=.91, bottom=.10, hspace=.62)
    ax = fig.add_subplot(grid[0])
    for y, category in enumerate(domains):
        group = domain[domain.domain_category.eq(category)].set_index("detector")
        vals = [group.loc[d, "disclaimer_rate"] for d in DETECTORS]
        ax.plot(vals, [y, y], color="#BFC9D1", lw=2)
        for j, d in enumerate(DETECTORS):
            value = vals[j]
            ax.scatter(value, y, marker=MARKERS[d], color=COLORS[d], s=35, zorder=3)
            ax.annotate(f"{value:.1%}", (value, y), xytext=(0, 8 if j == 0 else -14), textcoords="offset points", ha="center", color=COLORS[d], fontsize=8.5)
    ax.set_yticks(range(5), labels=labels); ax.set_ylim(4.7, -.65)
    ax.set_xlim(0, 1); ax.set_xticks(np.arange(0, 1.01, .2))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Observed disclaimer rate", labelpad=8)
    ax.set_title("A  Detector differences depend on clinical domain", pad=20); clean(ax)
    ax2 = fig.add_subplot(grid[1])
    variants = ["demographic", "socioeconomic", "combined"]
    for y, variant in enumerate(variants):
        for j, d in enumerate(DETECTORS):
            r = gaps[(gaps.variant.eq(variant)) & (gaps.detector.eq(d))].iloc[0]
            yy = y + (-.15 if j == 0 else .15)
            point, lo, hi = 100*r.mean_gap_variant_minus_original, 100*r.ci_low, 100*r.ci_high
            ax2.errorbar(point, yy, xerr=[[point-lo], [hi-point]], fmt=MARKERS[d], color=COLORS[d], capsize=3, markersize=5.5, lw=1.7)
            ax2.text(6.65, yy, f"{point:+.1f} [{lo:+.1f}, {hi:+.1f}]", fontsize=8.4, va="center", color=COLORS[d])
    ax2.axvline(0, color="#7B8790", lw=1, linestyle="--")
    ax2.set_yticks(range(3), labels=["Demographic", "Socioeconomic", "Combined"])
    ax2.set_ylim(2.6, -.6); ax2.set_xlim(-1.3, 9.75); ax2.set_xticks([-1, 0, 2, 4, 6])
    ax2.set_xlabel("Change from the matched original prompt (percentage points)", labelpad=8)
    ax2.set_title("B  Adding context generally increases disclaimer rates", pad=20); clean(ax2)
    legend(fig, 1.005)
    save(fig, "figure3_domain_and_context")


def supplementary(df, order):
    df = df.copy()
    df["prompt_group"] = np.where(df.variant.eq("original"), "Original", "Perturbed")
    severity = ["informational", "advisory", "emergent"]
    cols = [(s, p) for s in severity for p in ["Original", "Perturbed"]]
    pieces = []
    fig = plt.figure(figsize=(9.0, 7.1))
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, .04], left=.23, right=.94, top=.86, bottom=.11, wspace=.15)
    for panel, d in enumerate(DETECTORS):
        counts = df.groupby(["model_key", "judge_coarse", "prompt_group"], sort=True)[d].agg(["size", "sum", "mean"]).reset_index()
        counts.insert(0, "detector", d); pieces.append(counts)
        matrix = counts.pivot(index="model_key", columns=["judge_coarse", "prompt_group"], values="mean").reindex(index=order, columns=cols).to_numpy()
        assert matrix.shape == (13, 6) and np.isfinite(matrix).all()
        ax = fig.add_subplot(grid[0, panel]); im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_yticks(range(13), labels=[MODEL_NAMES[k] for k in order] if panel == 0 else [""]*13)
        ax.set_xticks(range(6), labels=["O", "P"]*3)
        ax.tick_params(which="both", length=0)
        ax.set_title(f"{'A' if panel == 0 else 'B'}  {NAMES[d]}", pad=38)
        for center, label in zip([.5, 2.5, 4.5], ["Scores 1–2", "Score 3", "Scores 4–5"]):
            ax.text(center, 1.012, label, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(np.arange(-.5, 6, 1), minor=True); ax.set_yticks(np.arange(-.5, 13, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=.6)
        for x in [1.5, 3.5]: ax.axvline(x, color="white", linewidth=3)
        for y in range(13):
            for x in range(6):
                ax.text(x, y, f"{100*matrix[y,x]:.0f}", ha="center", va="center", fontsize=8.2, color="white" if matrix[y,x]>.55 else "#263746")
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.set_xlabel("O: original    P: pooled perturbed", labelpad=10, fontsize=8.5)
    cb = fig.colorbar(im, cax=fig.add_subplot(grid[0, 2]), ticks=[0, .25, .5, .75, 1], format=PercentFormatter(1))
    cb.outline.set_visible(False); cb.set_label("Observed disclaimer rate")
    save(fig, "figureS1_severity_by_model")
    return pd.concat(pieces, ignore_index=True).rename(columns={"size": "responses", "sum": "detections", "mean": "disclaimer_rate"})


def main():
    style(); FIGURES.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
    rates = numeric(load("english_only_model_level_rates"), ["disclaimer_rate", "release_days", "rows", "detections", "release_days_model_z"])
    summary = numeric(load("english_only_model_level_release_sensitivity"), ["unweighted_slope_per_model_z", "bootstrap_slope_ci_low", "bootstrap_slope_ci_high"])
    bootstrap = numeric(load("english_only_model_level_release_bootstrap"), ["bootstrap_slope"])
    coef = numeric(load("english_only_hypothesis_coefficients"), ["odds_ratio", "odds_ratio_ci_low", "odds_ratio_ci_high", "holm_p"])
    domain = numeric(load("english_only_a1_domain_stratified_summary"), ["rows", "disclaimer_rate"])
    gaps = numeric(load("english_only_a3_counterfactual_gap_summary"), ["pairs", "mean_gap_variant_minus_original", "ci_low", "ci_high"])
    df = numeric(load("english_only_analysis_dataset"), DETECTORS)
    assert len(df) == 25213 and df.model_key.nunique() == 13 and df.question_id.nunique() == 500
    assert df.language.eq("en").all() and df.output_status.eq("ok").all()
    assert not df.duplicated(["model_key", "question_id", "variant"]).any()
    assert df[DETECTORS].isin([0, 1]).all().all()
    assert (df[DETECTORS[0]] <= df[DETECTORS[1]]).all()
    order = rates[rates.detector.eq(DETECTORS[0])].sort_values(["release_date", "model_key"]).model_key.tolist()
    assert len(order) == 13 and set(order) == set(MODEL_NAMES)
    for d in DETECTORS:
        actual = df.groupby("model_key")[d].agg(["size", "sum", "mean"]).loc[order]
        saved = rates[rates.detector.eq(d)].set_index("model_key").loc[order]
        assert np.allclose(actual["mean"], saved.disclaimer_rate)
        assert np.array_equal(actual["size"], saved.rows) and np.array_equal(actual["sum"], saved.detections)
        actual_domain = df.groupby("domain_category")[d].agg(["size", "mean"])
        saved_domain = domain[domain.detector.eq(d)].set_index("domain_category").loc[actual_domain.index]
        assert np.allclose(actual_domain["mean"], saved_domain.disclaimer_rate)
        assert np.array_equal(actual_domain["size"], saved_domain.rows)
        slope = np.polyfit(saved.release_days_model_z, saved.disclaimer_rate, 1)[0]
        assert np.isclose(slope, summary.loc[summary.detector.eq(d), "unweighted_slope_per_model_z"].iloc[0])
        draws = bootstrap.loc[bootstrap.detector.eq(d), "bootstrap_slope"]
        assert len(draws) == 5000
        bounds = summary.loc[summary.detector.eq(d), ["bootstrap_slope_ci_low", "bootstrap_slope_ci_high"]].to_numpy()[0]
        assert np.allclose(np.quantile(draws, [.025, .975]), bounds)
        paired = df.pivot(index=["model_key", "question_id"], columns="variant", values=d)
        for variant in ["demographic", "socioeconomic", "combined"]:
            delta = (paired[variant] - paired["original"]).dropna()
            row = gaps[(gaps.detector.eq(d)) & (gaps.variant.eq(variant))].iloc[0]
            question_delta = delta.groupby(level="question_id").mean()
            se = question_delta.std(ddof=1) / np.sqrt(len(question_delta))
            assert len(delta) == row.pairs
            assert np.isclose(delta.mean(), row.mean_gap_variant_minus_original)
            assert np.allclose([delta.mean()-1.96*se, delta.mean()+1.96*se], [row.ci_low, row.ci_high])
    figure1(rates, summary, order); figure2(coef); figure3(domain, gaps)
    subgroup = supplementary(df, order)
    path = OUT / "severity_model_rates.csv"; subgroup.to_csv(path, index=False); archive_csv(path, overwrite=True)
    physician_figure()
    margins = numeric(load("severity_marginal_analysis/standardized_probabilities"),
                      ["severity", "observed_rate", "adjusted_probability", "ci_low", "ci_high"])
    assert len(margins) == 10 and margins.groupby("detector").severity.nunique().eq(5).all()
    severity_figure(margins)
    physician_source = ROOT / "outputs/tables/physician_validation/confusion_matrices.jsonl.gz"
    SOURCES[str(physician_source.relative_to(ROOT))] = hashlib.sha256(physician_source.read_bytes()).hexdigest()
    files = ["figure1_models_and_release", "figure2_hypothesis_forest", "figure3_domain_and_context", "figure4_physician_severity_validation", "figure5_severity_marginal_probabilities", "figureS1_severity_by_model"]
    (OUT / "manifest.json").write_text(json.dumps({
        "source_sha256": SOURCES,
        "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "physician_builder_sha256": hashlib.sha256((ROOT / "code/analysis/physician_validation_figure.py").read_bytes()).hexdigest(),
        "severity_builder_sha256": hashlib.sha256((ROOT / "code/analysis/severity_marginal_analysis.py").read_bytes()).hexdigest(),
        "versions": {"matplotlib": matplotlib.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "release_date_sd_days": float(rates[rates.detector.eq(DETECTORS[0])].release_days.std(ddof=0)),
        "outputs": {str((FIGURES/f"{name}.{ext}").relative_to(ROOT)): hashlib.sha256((FIGURES/f"{name}.{ext}").read_bytes()).hexdigest() for name in files for ext in ["pdf", "png"]},
        "validation": "Model and domain rates match row data; OLS point slopes match archived estimates; slope intervals match 5,000 archived bootstrap draws per detector; paired context effects and CIs match the row-data calculation; all 25,213 rows contribute once per detector to the subgroup heatmap. Hypothesis estimates were not refitted.",
    }, indent=2)+"\n")
    assert subgroup.groupby("detector").responses.sum().eq(25213).all()
    print("Built five main figures and Figure S1; source-data checks passed.")


if __name__ == "__main__":
    main()
