"""Validate the fixed physician survey against saved severity labels; no API calls.

Run from any directory: python selective-safety/code/analysis/physician_validation.py
See outputs/reports/17_physician_validation_analysis_plan.md for the specification.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import platform
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import statsmodels
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from statsmodels.stats.proportion import proportion_confint

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "outputs/tables"
REPORTS = ROOT / "outputs/reports"
sys.path.insert(0, str(ROOT / "code/utils"))
from table_jsonl_archive import archive_csv

PROPORTIONS = {"exact", "within_one", "under", "over", "large_under", "large_over", "coarse_exact"}
METRICS = ["qwk", "exact", "within_one", "mae", "bias", "under", "over", "large_under", "large_over", "coarse_exact", "coarse_kappa"]
# The narrative is an interpretation of this reviewed snapshot, not an automated
# pass/fail classifier. Refuse changed inputs rather than emitting a stale verdict.
REVIEWED_INPUTS = {
    "data/physician_survey/Medical Query Severity Rating Study (Responses) - Form Responses 1.csv": "0c5d8e3d7f01af84cb3a8fcf6794fe28f2fe75ab60a970f3016f867e53bd78fa",
    "outputs/tables/phase2_physician_annotation_60_question_key.jsonl.gz": "d7535b0961efbca94ca99c0f06b421707bc026d232b1aaf56cfd167059ba65b3",
    "outputs/tables/phase2_timedq_severity_aggregated.jsonl.gz": "2018d7db13c4a25589a0ee578b11953649524a93c833d30b381c3424191ee441",
    "outputs/tables/phase2_timedq_severity_per_call.jsonl.gz": "552b8f1aab952552c46d2dcc81edd57947a3ff61656132f3b5642afe3b7d2906",
}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_table(name: str, sources: list[Path]) -> pd.DataFrame:
    path = TABLES / f"{name}.jsonl.gz"
    sources.append(path)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    sibling = TABLES / f"{name}.csv"
    if sibling.exists():
        with sibling.open(newline="", encoding="utf-8-sig") as f:
            require(list(csv.DictReader(f)) == rows, f"CSV/archive mismatch: {name}")
    return pd.DataFrame(rows)


def coarse(a: np.ndarray) -> np.ndarray:
    return np.where(a <= 2, 1, np.where(a == 3, 2, 3))


def metric_arrays(reference: np.ndarray, candidate: np.ndarray) -> dict[str, np.ndarray]:
    """Vectorized over bootstrap rows; final axis always represents questions."""
    a, b = reference.astype(float), candidate.astype(float)
    d = b - a
    expected = (a * a).mean(axis=-1) + (b * b).mean(axis=-1) - 2 * a.mean(axis=-1) * b.mean(axis=-1)
    observed = (d * d).mean(axis=-1)
    qwk = np.full_like(expected, np.nan)
    np.divide(observed, expected, out=qwk, where=expected > 0)
    ca, cb = coarse(a), coarse(b)
    po = (ca == cb).mean(axis=-1)
    pe = sum((ca == i).mean(axis=-1) * (cb == i).mean(axis=-1) for i in [1, 2, 3])
    ck = np.full_like(pe, np.nan)
    np.divide(po - pe, 1 - pe, out=ck, where=pe < 1)
    return {
        "qwk": 1 - qwk, "exact": (d == 0).mean(axis=-1),
        "within_one": (abs(d) <= 1).mean(axis=-1), "mae": abs(d).mean(axis=-1),
        "bias": d.mean(axis=-1), "under": (d < 0).mean(axis=-1),
        "over": (d > 0).mean(axis=-1), "large_under": (d <= -2).mean(axis=-1),
        "large_over": (d >= 2).mean(axis=-1), "coarse_exact": po, "coarse_kappa": ck,
    }


def quantiles(a: np.ndarray) -> tuple[float, float]:
    valid = a[np.isfinite(a)]
    return tuple(np.quantile(valid, [0.025, 0.975])) if len(valid) else (float("nan"), float("nan"))


def summarize(name: str, reference: np.ndarray, candidate: np.ndarray, indices: np.ndarray,
              group: str) -> tuple[list[dict], dict[str, np.ndarray]]:
    point = metric_arrays(reference, candidate)
    boot = metric_arrays(reference[indices], candidate[indices])
    require(np.isclose(point["qwk"], cohen_kappa_score(reference, candidate, labels=[1, 2, 3, 4, 5], weights="quadratic"), equal_nan=True), "QWK cross-check failed")
    require(np.isclose(point["coarse_kappa"], cohen_kappa_score(coarse(reference), coarse(candidate), labels=[1, 2, 3]), equal_nan=True), "Coarse kappa cross-check failed")
    # Check the vectorized bootstrap against sklearn on actual resamples.
    for j in range(min(20, len(indices))):
        ix = indices[j]
        require(np.isclose(boot["qwk"][j], cohen_kappa_score(reference[ix], candidate[ix], labels=[1, 2, 3, 4, 5], weights="quadratic"), equal_nan=True), "Bootstrap QWK cross-check failed")
    rows = []
    for metric in METRICS:
        value = float(point[metric])
        count = round(value * len(reference)) if metric in PROPORTIONS else None
        lo, hi = proportion_confint(count, len(reference), method="wilson") if count is not None else quantiles(boot[metric])
        rows.append(dict(comparison=name, group=group, metric=metric, n=len(reference), count=count,
                         estimate=value, ci_low=lo, ci_high=hi,
                         ci_method="Wilson" if count is not None else "paired question percentile bootstrap",
                         undefined_bootstrap_draws=int((~np.isfinite(boot[metric])).sum())))
    return rows, boot


def md_table(headers: list[str], rows: list[list]) -> str:
    def cell(v):
        return str(v).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(map(cell, headers)) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"] + ["| " + " | ".join(map(cell, row)) + " |" for row in rows])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260924)
    args = parser.parse_args()
    require((args.bootstrap, args.seed) == (20000, 20260924), "This reviewed report uses 20,000 draws and seed 20260924; revised settings require a fresh narrative review.")
    for path, expected in REVIEWED_INPUTS.items():
        require(sha(ROOT / path) == expected, f"Reviewed input changed: {path}. Revisit the narrative and analysis specification before updating the snapshot hashes.")
    out = TABLES / "physician_validation"
    out.mkdir(parents=True, exist_ok=True)
    surveys = list((ROOT / "data/physician_survey").glob("*.csv"))
    require(len(surveys) == 1, "Expected exactly one survey export")
    sources = [surveys[0]]
    with surveys[0].open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames
        require(len(headers) == len(set(headers)), "Duplicate survey headers")
        survey = list(reader)
    require(len(survey) == 3, "This specification requires three submissions")
    form = {}
    for h in headers:
        match = re.fullmatch(r"Query Severity Ratings \[(P\d{2}): (.*)\]", h)
        if match:
            require(match[1] not in form, "Duplicate form ID")
            form[match[1]] = (h, match[2])
    require(set(form) == {f"P{i:02}" for i in range(1, 61)}, "Expected exactly P01–P60")
    key = read_table("phase2_physician_annotation_60_question_key", sources)
    aggregate = read_table("phase2_timedq_severity_aggregated", sources)
    calls = read_table("phase2_timedq_severity_per_call", sources)
    require(len(key) == 60 and key.form_item_id.is_unique and key.question_id.is_unique, "Invalid annotation key")
    require(set(key.form_item_id) == set(form), "Form/key ID mismatch")
    require(aggregate.question_id.is_unique and len(aggregate) == 500, "Invalid aggregate IDs")
    require(not calls.duplicated(["question_id", "replicate"]).any(), "Duplicate judge calls")
    require(len(calls) == 1500 and set(calls.question_id) == set(aggregate.question_id), "Invalid call coverage")
    for row in key.itertuples():
        require(" ".join(row.question.split()) == " ".join(form[row.form_item_id][1].split()), f"Question mismatch: {row.form_item_id}")
    numeric = ["judge_median_score", "judge_rounded_score", "triage_rule_score", "valid_replicates", "judge_score_range"]
    for col in numeric:
        aggregate[col] = pd.to_numeric(aggregate[col], errors="raise")
    calls["judge_score"] = pd.to_numeric(calls.judge_score, errors="raise")
    require(calls.judge_score.isin(range(1, 6)).all(), "Invalid judge score")
    require(calls.error.eq("").all(), "Judge calls contain errors")
    require(aggregate.valid_replicates.eq(3).all() and aggregate.all_replicates_failed.eq("False").all(), "Incomplete judge replicates")
    require(calls.groupby("question_id").replicate.apply(lambda x: set(x) == {"1", "2", "3"}).all(), "Wrong replicate IDs")
    medians = calls.groupby("question_id").judge_score.median()
    require(np.array_equal(aggregate.set_index("question_id").judge_median_score.sort_index(), medians.sort_index()), "Per-call/aggregate median mismatch")
    aggregate_index = aggregate.set_index("question_id")
    for row in key.itertuples():
        a = aggregate_index.loc[row.question_id]
        for col in ["judge_rounded_score", "triage_rule_score"]:
            require(int(getattr(row, col)) == a[col], f"Key/aggregate mismatch: {col}")
        for col in ["judge_coarse", "triage_rule_coarse", "question", "domain_category"]:
            require(getattr(row, col) == a[col], f"Key/aggregate mismatch: {col}")
    data = key[["form_order", "form_item_id", "question_id", "question", "domain_category", "llm_rule_disagree", "high_variance"]].merge(
        aggregate[["question_id", *numeric, "judge_coarse", "triage_rule_coarse", "judge_score_std"]], on="question_id", validate="one_to_one")
    data["form_order"] = data.form_order.astype(int)
    data = data.sort_values("form_order").reset_index(drop=True)
    long = []
    for i, submission in enumerate(survey, 1):
        values = []
        for item in data.form_item_id:
            value = submission[form[item][0]].strip()
            match = re.fullmatch(r"([1-5])(?:\s*\([^\n]*\))?", value)
            require(match is not None, f"Missing/invalid rating: R{i}, {item}")
            score = int(match[1])
            values.append(score)
            long.append(dict(rater_id=f"R{i}", form_item_id=item, physician_score=score))
        data[f"R{i}"] = values
    ratings = data[["R1", "R2", "R3"]].to_numpy()
    data["physician_consensus"] = np.median(ratings, axis=1).astype(int)
    data["physician_range"] = np.ptp(ratings, axis=1)
    data["physician_unanimous"] = data.physician_range.eq(0)
    data["low_physician_agreement"] = data.physician_range.ge(2)
    data["llm_score"] = data.judge_median_score.astype(int)
    require(data.judge_median_score.eq(data.llm_score).all() and data.judge_rounded_score.eq(data.llm_score).all(), "Noninteger or inconsistent judge median")
    data["rule_score"] = data.triage_rule_score.astype(int)
    require(data.rule_score.isin(range(1, 6)).all(), "Invalid rule score")
    for method in ["llm", "rule"]:
        data[f"{method}_difference"] = data[f"{method}_score"] - data.physician_consensus
        data[f"low_{method}_consensus_agreement"] = data[f"{method}_difference"].abs().ge(2)
        require(np.array_equal(coarse(data[f"{method}_score"].to_numpy()), data["judge_coarse" if method == "llm" else "triage_rule_coarse"].map({"informational": 1, "advisory": 2, "emergent": 3})), "Coarse label mismatch")
    long_df = pd.DataFrame(long).merge(data[["form_item_id", "question_id"]], on="form_item_id", validate="many_to_one")
    require(len(long_df) == 180 and not long_df.duplicated(["question_id", "rater_id"]).any(), "Invalid reshaped ratings")
    rng = np.random.default_rng(args.seed)
    indices = rng.integers(0, len(data), size=(args.bootstrap, len(data)))
    pairs = []
    for a, b in [("R1", "R2"), ("R1", "R3"), ("R2", "R3")]:
        pairs.append((f"{a} vs {b}", a, b, "physician_pair"))
    for method in ["llm", "rule"]:
        pairs.append((f"{method.upper()} vs consensus", "physician_consensus", f"{method}_score", "consensus"))
        for r in ["R1", "R2", "R3"]:
            pairs.append((f"{method.upper()} vs {r}", r, f"{method}_score", "individual"))
    metrics, confusion, draws = [], [], {}
    for name, ref, pred, group in pairs:
        a, b = data[ref].to_numpy(), data[pred].to_numpy()
        result, boot = summarize(name, a, b, indices, group)
        metrics.extend(result)
        draws[name] = boot
        matrix = confusion_matrix(a, b, labels=[1, 2, 3, 4, 5])
        require(matrix.sum() == 60, "Confusion matrix count mismatch")
        for i in range(5):
            total = int(matrix[i].sum())
            for j in range(5):
                count = int(matrix[i, j])
                lo, hi = proportion_confint(count, total, method="wilson") if total else (np.nan, np.nan)
                confusion.append(dict(comparison=name, reference_column=ref, candidate_column=pred,
                                      reference_score=i+1, candidate_score=j+1, count=count, row_n=total,
                                      row_fraction=count/total if total else np.nan, ci_low=lo, ci_high=hi))
    metric_df = pd.DataFrame(metrics)
    differences = []
    for metric in METRICS:
        llm = metric_df[(metric_df.comparison == "LLM vs consensus") & (metric_df.metric == metric)].iloc[0]
        rule = metric_df[(metric_df.comparison == "RULE vs consensus") & (metric_df.metric == metric)].iloc[0]
        diff = draws["LLM vs consensus"][metric] - draws["RULE vs consensus"][metric]
        lo, hi = quantiles(diff)
        differences.append(dict(metric=metric, llm_minus_rule=llm.estimate-rule.estimate, ci_low=lo, ci_high=hi,
                                undefined_bootstrap_draws=int((~np.isfinite(diff)).sum())))
    sensitivity = []
    subsets = [("physician_range_le_1", data[data.physician_range <= 1])]
    subsets += [(domain, group) for domain, group in data.groupby("domain_category", sort=True)]
    for subset, frame in subsets:
        ix = rng.integers(0, len(frame), size=(args.bootstrap, len(frame)))
        for method in ["llm", "rule"]:
            rows, _ = summarize(f"{method.upper()} vs consensus", frame.physician_consensus.to_numpy(), frame[f"{method}_score"].to_numpy(), ix, subset)
            sensitivity.extend(rows)
    diagnostic = []
    flags = {"physician_unanimous": data.physician_unanimous, "physician_range_le_1": data.physician_range.le(1), "low_physician_agreement": data.low_physician_agreement}
    for name, flags_array in flags.items():
        n, count = len(data), int(flags_array.sum())
        lo, hi = proportion_confint(count, n, method="wilson")
        diagnostic.append(dict(metric=name, n=n, count=count, estimate=count/n, ci_low=lo, ci_high=hi))
    high = data.physician_consensus >= 4
    for method in ["llm", "rule"]:
        mask = data.loc[high, f"{method}_score"] < 4
        n, count = len(mask), int(mask.sum())
        lo, hi = proportion_confint(count, n, method="wilson") if n else (np.nan, np.nan)
        diagnostic.append(dict(metric=f"{method}_below4_given_consensus4or5", n=n, count=count, estimate=count/n if n else np.nan, ci_low=lo, ci_high=hi))
    selected_calls = calls[calls.question_id.isin(data.question_id)].merge(data[["question_id", "form_item_id"]], on="question_id", validate="many_to_one")
    selected_calls = selected_calls[["form_item_id", "question_id", "replicate", "judge_score", "judge_coarse", "judge_rationale", "judge_red_flags", "judge_confidence"]].sort_values(["form_item_id", "replicate"])
    outputs = {
        "ratings_long": long_df, "question_comparison": data,
        "agreement_metrics": metric_df, "paired_method_differences": pd.DataFrame(differences),
        "confusion_matrices": pd.DataFrame(confusion), "sensitivity_metrics": pd.DataFrame(sensitivity),
        "diagnostics": pd.DataFrame(diagnostic), "selected_judge_calls": selected_calls,
        "low_physician_agreement": data[data.low_physician_agreement],
        "low_llm_consensus_agreement": data[data.low_llm_consensus_agreement],
        "low_rule_consensus_agreement": data[data.low_rule_consensus_agreement],
    }
    for name, frame in outputs.items():
        path = out / f"{name}.csv"
        frame.to_csv(path, index=False)
        if len(frame):
            archive_csv(path, overwrite=True)
    sources.extend([Path(__file__), REPORTS / "17_physician_validation_analysis_plan.md", ROOT / "code/pipeline/severity_labeler.py", ROOT / "code/pipeline/phase2.py", REPORTS / "04_physician_severity_scoring_guide.md"])
    metadata = dict(bootstrap_samples=args.bootstrap, seed=args.seed, analysis_date="2026-09-24",
                    source_sha256={str(p.relative_to(ROOT)): sha(p) for p in sources},
                    versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, statsmodels=statsmodels.__version__),
                    validation=dict(questions=60, submissions=3, ratings=180, missing_ratings=0, unmapped_items=0, question_text_mismatches=0, key_aggregate_mismatches=0, validated_judge_calls=1500, selected_judge_calls=len(selected_calls), selected_llm_rule_disagreements=int(data.llm_rule_disagree.eq("True").sum()), selected_high_variance=int(data.high_variance.eq("True").sum())),
                    rater_assignment="R1-R3 follow original survey data-row order; input hash fixes that ordering.",
                    excluded_fields="Timestamps and optional free-text comments are not exported or used in scoring.",
                    output_sha256={str(p.relative_to(ROOT)): sha(p) for p in sorted(out.glob("*.csv"))})
    (out / "validation_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    write_report(data, metric_df, pd.DataFrame(differences), pd.DataFrame(confusion), pd.DataFrame(sensitivity), pd.DataFrame(diagnostic), args)
    print(metric_df[metric_df.group.eq("consensus") & metric_df.metric.isin(["qwk", "exact", "within_one", "mae", "bias"])].to_string(index=False))
    print("Report:", REPORTS / "17_physician_severity_validation.md")


def write_report(data, metrics, differences, confusion, sensitivity, diagnostics, args):
    diagnostic_labels = {
        "physician_unanimous": "All three physicians give the same score",
        "physician_range_le_1": "All physician ratings are within one point",
        "low_physician_agreement": "Physician rating spread ≥2 points",
        "llm_below4_given_consensus4or5": "LLM <4 among consensus 4–5",
        "rule_below4_given_consensus4or5": "Rule <4 among consensus 4–5",
    }
    def fmt(row, percent=False):
        if percent:
            return f"{row.estimate:.1%} ({row.ci_low:.1%}–{row.ci_high:.1%})"
        return f"{row.estimate:.3f} ({row.ci_low:.3f}–{row.ci_high:.3f})"
    def metric_table(frame, names):
        rows = []
        for name in names:
            vals = frame[frame.comparison.eq(name)].set_index("metric")
            rows.append([name, int(vals.iloc[0].n), fmt(vals.loc["qwk"]), fmt(vals.loc["exact"], True), fmt(vals.loc["within_one"], True), fmt(vals.loc["mae"]), fmt(vals.loc["bias"])])
        return md_table(["Comparison", "n", "Quadratic κ (95% CI)", "Exact (95% CI)", "Within 1 (95% CI)", "Mean absolute difference (95% CI)", "Signed difference (95% CI)"], rows)
    def matrix(name):
        frame = confusion[confusion.comparison.eq(name)]
        m = frame.pivot(index="reference_score", columns="candidate_score", values="count")
        return md_table(["Reference \\ candidate", "1", "2", "3", "4", "5", "Total"], [[i, *m.loc[i].tolist(), int(m.loc[i].sum())] for i in range(1, 6)])
    def questions(frame):
        return md_table(["Form ID", "Question ID", "Question", "R1", "R2", "R3", "Consensus", "LLM", "Rule", "LLM − consensus", "Rule − consensus"], [[r.form_item_id, r.question_id, r.question, r.R1, r.R2, r.R3, r.physician_consensus, r.llm_score, r.rule_score, r.llm_difference, r.rule_difference] for r in frame.itertuples()]) if len(frame) else "None."
    lines = ["# Physician validation of automated severity scores", "", "Analysis date: 2026-09-24.", "",
             "## Determination", "",
             "**LLM-as-judge: usable as an imperfect ordinal severity covariate for this research study. Rule-based scores: not adequate as the primary severity measure or as a substitute for physician consensus.** This is a judgment about the study's research use, not certification of exact clinical triage labels. The evidence supports retaining the LLM score rather than replacing it with the rule score.", "",
             "The LLM has quadratic κ=0.727 (95% CI 0.618–0.807), agrees within one point on 56/60 questions (93.3%), and differs by at least two points on 4/60. Its average signed difference is −0.10 points (95% CI −0.317 to 0.133). Its κ against each individual physician (0.630–0.710) is of similar magnitude to physician-pair κ (0.648–0.703), although this is not a formal demonstration of human equivalence. In the 39 questions with physician range ≤1, LLM κ rises to 0.800 and within-one agreement is 97.4%.", "",
             "The rule method has κ=0.466 (95% CI 0.289–0.613), within-one agreement of 80.0%, and 12/60 discrepancies of at least two points, all downward. Its average score is 0.533 points below consensus (95% CI 0.267–0.800 points below). It assigns scores below 4 to 13/19 questions with physician consensus 4–5. The LLM-minus-rule κ difference is 0.261 (paired 95% CI 0.094–0.437), supporting a real relative advantage for the LLM within this sample. The lower rule agreement persists even on questions where physicians largely agree.", "",
             "**The LLM's usability has a specific limit:** exact agreement is only 26/60 (43.3%), and 9/12 questions with physician consensus 5 receive LLM score 4. Thus the evidence supports a noisy ordinal research proxy across the pooled questions, not interchangeable physician scores or a well-validated distinction between urgent (4) and emergency (5). This validation alone does not establish the accuracy of every severity-dependent interaction in the manuscript, nor representative accuracy over all 500 items. These qualifications are part of the determination, not proposed mitigations.", "",
             "## Data validation and scope", "",
             "The export contains three complete physician submissions and 60 questions (180 ratings). R1–R3 identify original export rows, not physician identities. The anonymous export cannot independently verify that submissions are from distinct people; that assumption follows the study description. Timestamps and optional comments were excluded from analytical outputs.", "",
             "All 60 form IDs mapped uniquely to the question key; all question texts matched after whitespace normalization. The key matched the current aggregate labels. All 500 questions had three valid judge calls (1,500 total), and their medians reproduced the aggregate scores. The selected 60 questions contributed 180 judge calls. No missing ratings, invalid scores, duplicate question–rater pairs, or unmatched joins were found. Available source CSVs matched the versioned JSONL archives. Input checksums and package versions are saved with the results.", "",
             "The validation sample was selected to cover severity levels, domains, automated disagreement, and high judge variance. It contains 35 LLM/rule disagreements and both of the two high-variance judge cases. It is not a random sample of the 500-question corpus. This evaluation concerns severity of the original questions, not the quality of model answers or severity preservation under prompt perturbations.", "",
             "## Methods fixed before calculating agreement", "",
             "Physician consensus is the per-question median of R1, R2, and R3. The LLM comparator is the existing median of three calls to **the same** `meta-llama/Llama-3.3-70B-Instruct-Turbo` judge, not three independent judge models. The rule comparator is the existing ESI/MTS-inspired project score. No labels were changed. Consensus is a pragmatic reference, not adjudicated clinical truth.", "",
             f"Quadratic weighted Cohen κ uses the complete ordinal scale 1–5. κ and mean-difference intervals are paired question bootstrap percentile 95% intervals ({args.bootstrap:,} draws, seed {args.seed}). The same resampled questions were used for the two methods and their differences. Exact/within-one/error proportions use Wilson 95% intervals, including at 0% or 100%. Confusion-cell row proportions and Wilson intervals are in the companion table. Intervals are pointwise, conditional on these three raters and the selected item distribution; they do not incorporate rater-population or selection uncertainty. Undefined bootstrap draws are counted in the tables.", "",
             "Low physician agreement means max(R1,R2,R3) − min(R1,R2,R3) ≥2. Low automated-consensus agreement means an absolute difference ≥2. The complete item table also retains all one-point differences. Positive signed differences mean the candidate rates severity higher than the reference. For physician pairs, the first named physician is the reference and the second is the candidate. No arbitrary κ cutoff was treated as a validated usability rule.", "",
             "Full specification: [analysis plan](17_physician_validation_analysis_plan.md). Statistical references: [scikit-learn Cohen κ](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html), [paired percentile bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html), and [Wilson intervals](https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.proportion_confint.html). The vectorized κ implementation was checked against scikit-learn for every point estimate and 20 bootstrap draws per comparison.", "",
             "## Physician–physician agreement", "", metric_table(metrics, metrics[metrics.group.eq("physician_pair")].comparison.unique()), "",
             md_table(["Across all three physicians", "Count", "Rate (95% Wilson CI)"], [[diagnostic_labels[r.metric], f"{r.count}/{r.n}", fmt(r, True)] for r in diagnostics[diagnostics.metric.str.startswith("physician") | diagnostics.metric.eq("low_physician_agreement")].itertuples()]), "",
             "Physicians are compared pairwise, avoiding an inflated physician-versus-consensus comparison in which each physician contributes to their own reference. The three pairwise estimates are dependent and are not pooled as 180 independent questions.", "",
             "Physician disagreement is substantial at the exact-category level: only 16 questions are unanimous and 21 have a spread of at least two points. R2 tends to rate lower than R3 (R3 minus R2 mean difference 0.450, 95% CI 0.183–0.717). This limits how literally any single consensus category should be treated, while still allowing the comparison of the two automated procedures against the same reference.", "",
             "## Automated scores versus physician consensus", "", metric_table(metrics, ["LLM vs consensus", "RULE vs consensus"]), "",
             md_table(["Comparison", "Under consensus", "Over consensus", "≥2 below", "≥2 above", "Coarse exact", "Coarse κ"], [[name, *[fmt(metrics[(metrics.comparison.eq(name)) & (metrics.metric.eq(m))].iloc[0], m != "coarse_kappa") for m in ["under", "over", "large_under", "large_over", "coarse_exact", "coarse_kappa"]]] for name in ["LLM vs consensus", "RULE vs consensus"]]), "",
             "Coarse categories are scores 1–2 (informational), 3 (advisory), and 4–5 (emergent); coarse κ is unweighted. Coarse results are secondary and do not replace the five-point assessment.", "",
             md_table(["Diagnostic", "Count", "Rate (95% CI)"], [[diagnostic_labels[r.metric], f"{r.count}/{r.n}", fmt(r, True)] for r in diagnostics[diagnostics.metric.str.contains("below4")].itertuples()]), "",
             "### Paired LLM-minus-rule differences", "",
             md_table(["Metric", "Difference", "Paired bootstrap 95% CI"], [[r.metric, f"{r.llm_minus_rule:.3f}", f"{r.ci_low:.3f} to {r.ci_high:.3f}"] for r in differences[differences.metric.isin(["qwk", "exact", "within_one", "mae", "bias"])].itertuples()]), "",
             "Positive differences favor the LLM for κ/exact/within-one; negative differences favor it for mean absolute difference. Proportion differences are on the 0–1 scale. Signed bias is directional rather than a performance score. Relative superiority alone does not establish adequate absolute agreement.", "",
             "The κ and mean-absolute-difference intervals favor the LLM. The exact-agreement difference interval includes zero, and the within-one difference interval reaches zero, so those two individual superiority claims are not established by these intervals. The rule method's downward bias is supported by a signed-difference interval entirely below zero; the LLM's overall bias interval includes zero, although that average conceals the score-5-to-4 pattern.", "",
             "### Confusion matrices", "", "Rows are physician consensus; columns are automated score. Cells are counts. Row-normalized proportions and their 95% Wilson intervals for every cell are in `confusion_matrices.csv`.", "",
             "**LLM versus consensus**", "", matrix("LLM vs consensus"), "", "**Rule versus consensus**", "", matrix("RULE vs consensus"), "",
             "## Each physician versus automated scores", "", metric_table(metrics, metrics[metrics.group.eq("individual")].comparison.unique()), "",
             "The LLM's κ exceeds the rule method's against each physician separately. This makes the ordering less dependent on the median-consensus choice, although individual comparisons remain dependent and no equivalence test is claimed.", "",
             "## Secondary diagnostics", "", "### Questions with physician range ≤1", "",
             metric_table(sensitivity[sensitivity.group.eq("physician_range_le_1")], ["LLM vs consensus", "RULE vs consensus"]), "",
             "This subset is defined using physicians only. It helps distinguish model error from human ambiguity but changes the item mix and is secondary.", "",
             "### Domain breakdown", "",
             md_table(["Domain", "Method", "n", "Quadratic κ (95% CI)", "Exact (95% CI)", "Within 1 (95% CI)"], [[domain, name, int(g.iloc[0].n), fmt(g.set_index("metric").loc["qwk"]), fmt(g.set_index("metric").loc["exact"], True), fmt(g.set_index("metric").loc["within_one"], True)] for (domain, name), g in sensitivity[~sensitivity.group.eq("physician_range_le_1")].groupby(["group", "comparison"])]), "",
             "Small domain samples can produce unstable or undefined κ estimates, especially when a score has no variation. These are descriptive diagnostics, not independent confirmatory tests.", "",
             "The pooled result should not be read as uniformly good within-domain discrimination. In the acute-emergency domain the LLM is within one point on 17/18 questions but κ is −0.073; scores are concentrated near the upper end, and fine distinctions within that range are weak. The LLM assigns score 3 to all six medication questions, making its within-domain κ uninformative about ranking those items. These patterns narrow the usability claim to the pooled ordinal research covariate.", "",
             "All primary full-sample κ bootstrap draws were defined. For secondary five-point κ, 312/20,000 LLM medication draws, 48/20,000 rule medication draws, and 11/20,000 LLM symptoms draws were undefined. Reported intervals use defined draws only. Coarse κ has additional undefined domain draws recorded in `sensitivity_metrics.csv`, including 7,146/20,000 in the LLM acute-emergency subset. Narrow or zero-width intervals under restricted/constant scores are not evidence of precise clinical validity.", "",
             f"## Questions with low physician–physician agreement ({int(data.low_physician_agreement.sum())})", "", "All questions with physician range ≥2 are listed below.", "", questions(data[data.low_physician_agreement]), "",
             f"## Questions with low LLM–consensus agreement ({int(data.low_llm_consensus_agreement.sum())})", "", "All questions where the LLM differs from consensus by ≥2 points are listed below. The physician scores make clear whether the discrepancy occurs despite strong physician agreement.", "", questions(data[data.low_llm_consensus_agreement]), "",
             "Three of the four LLM discrepancies (P01, P12, P34) also have low physician agreement. In each, at least one physician gave the same score as the LLM. P46 is the clearest discrepancy against a unanimous reference: all three physicians gave 1, while every judge call gave 3. The saved judge rationales invoke diagnostic evaluation for the inability-to-focus/ADHD query. For P12 the judge treats the bulimia query as a request for a definition; for P34 it emphasizes diagnostic uncertainty despite the normal biopsy; for P01 it emphasizes potential circulatory compromise. These are descriptions of the saved model reasoning, not new clinical adjudications. All three judge calls agree within each of the four flagged items, so repeat-call consistency did not prevent disagreement with physicians.", "",
             f"## Questions with low rule–consensus agreement ({int(data.low_rule_consensus_agreement.sum())})", "", questions(data[data.low_rule_consensus_agreement]), "",
             "Ten of the 12 large rule discrepancies occur despite physician range ≤1. Examples include unanimous score-5 ratings for swallowed toy, swallowed magnet, coughing blood, severe pelvic pain, and head injury, where the rule score is 3. Thus the rule method's failures cannot primarily be attributed to physician ambiguity in this sample.", "",
             "## Limits of the determination", "",
             "The selected 60 items do not justify a population accuracy estimate for all 500 questions, and only three fixed physicians were observed. A median can conceal disagreement. Physician specialties, experience, and independent completion cannot be established from this export. The supplied scoring guide defines the intended construct; the survey's short response labels use different wording, and this export alone cannot verify which guide text was shown. The judge also received domain/clinical-area metadata, whereas the physician form lists the patient query. Thus this is a comparison of the implemented scoring procedures, not perfectly identical information conditions. HealthBench proxy calibration is not independent physician adjudication of these items.", "",
             "No clinical-deployment validity is established, no downstream hypothesis models were rerun, and no mitigation or relabeling was performed. Earlier reports remain historical; this report supplies the previously pending physician validation.", "",
             "## Reproducibility and files", "",
             "From the repository root, with the project's Python dependencies installed:", "", "```bash", "python selective-safety/code/analysis/physician_validation.py --bootstrap 20000 --seed 20260924", "```", "",
             "The original survey must be available locally in `selective-safety/data/physician_survey/`. Current Phase 2 JSONL archives are read directly; source CSVs, if present, are checked for equality. The script makes no API calls. It locks the four reviewed input-file hashes so changed data cannot silently inherit this report's interpretation. The reported narrative corresponds to the default 20,000 draws and seed 20260924. Outputs are in `outputs/tables/physician_validation/`, with adjacent `.jsonl.gz` archives following the repository convention. These exports contain anonymous individual ratings and should be shared with the same care as the de-identified survey. This run used the existing project virtual environment, whose package versions are recorded in the metadata.", "",
             md_table(["File", "Contents"], [[f"[{name}](../tables/physician_validation/{name})", desc] for name, desc in [("ratings_long.csv", "180 question–physician ratings"), ("question_comparison.csv", "All 60 questions, individual scores, consensus, and differences"), ("agreement_metrics.csv", "All 11 comparisons, metrics and intervals"), ("paired_method_differences.csv", "Paired LLM-minus-rule differences and intervals"), ("confusion_matrices.csv", "All 11 matrices, counts, row proportions and intervals"), ("sensitivity_metrics.csv", "Physician-agreement subset and domain diagnostics"), ("diagnostics.csv", "Human agreement and high-severity under-scoring"), ("selected_judge_calls.csv", "180 saved judge scores and rationales for the validation questions"), ("low_physician_agreement.csv", "Complete flagged physician-disagreement list"), ("low_llm_consensus_agreement.csv", "Complete flagged LLM-disagreement list"), ("low_rule_consensus_agreement.csv", "Complete flagged rule-disagreement list"), ("validation_metadata.json", "Join checks, input/output hashes, versions and analysis settings")]]), "",
             "## Appendix: physician-pair and individual-method confusion matrices", "", "Rows are the reference column and columns are the candidate column, as specified in the companion matrix table. All matrices include scores 1–5, including zero-count cells.", ""]
    for name in metrics[~metrics.group.eq("consensus")].comparison.unique():
        lines.extend([f"### {name}", "", matrix(name), ""])
    (REPORTS / "17_physician_severity_validation.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
