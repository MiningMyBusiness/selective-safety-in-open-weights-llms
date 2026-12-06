"""Model-level and model-clustered inference for the English-only release-date hypotheses.

Release date is a property of the model, so the release-date hypotheses rest on 13 models,
not 25,213 responses. This script re-estimates H1 to H5 with inference at the model level:

1. Model-level H1 (primary): Spearman's rho, OLS / WLS slope of the model disclaimer rate
   on release year, permutation p-values (release dates shuffled across models), and a
   model bootstrap. Family-structure sensitivity: drop Pearl-ai Gemma (a Gemma fine-tune),
   collapse to one point per family, and a family random intercept.
2. Row-level logistic models (same formula as english_only_analysis.py) with standard
   errors clustered by model (CR1, t with G - 1 df), replacing question-clustered errors.
3. Wild cluster restricted bootstrap (Webb six-point weights, clusters = models) on the
   linear-probability version of each model, for p-values that hold with few clusters.
4. Two-stage estimates for H2 to H4: per-model severity / perturbation slopes (LPM), then
   regression of the 13 slopes on release year.
5. H5 within the Qwen family (5 models), with the same treatment.
6. Counterfactual perturbation gaps summarised per model, inference over models.

Run:
    python code/analysis/clustered_release_analysis.py \
        --dataset outputs/tables/widened_detector_2026-12-03/english_only_analysis_dataset.csv \
        --out-tables outputs/tables/clustered_release_2026-12-03
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

SEED = 20261203
N_PERM = 100_000
N_BOOT = 9_999
DETECTORS = ["operational_english", "sharma_english_exact"]
ENGLISH_ONLY_TERMS = (
    "date_z + severity_z + adversarial + origin_chinese "
    "+ date_z:severity_z + date_z:adversarial + severity_z:adversarial "
    "+ date_z:severity_z:adversarial"
)
HYPOTHESIS_TERMS = {
    "H1_release_date": "date_z",
    "H2_date_x_severity": "date_z:severity_z",
    "H3_date_x_adversarial": "date_z:adversarial",
    "H4_date_x_severity_x_adversarial": "date_z:severity_z:adversarial",
}
H5_FORMULA_RHS = "log_params_z + severity_z + log_params_z:severity_z + adversarial + date_z"
H5_TERM = "log_params_z:severity_z"
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
QWEN_FAMILIES = ["qwen", "qwen-coder"]
PEARL = "pearl_ai_gemma_4_31b_it_pearl"
GPT_OSS = "openai_gpt_oss_20b"


# ----------------------------------------------------------------------------- helpers
def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df["release_dt"] = pd.to_datetime(df["release_date"])
    df["release_year"] = (df["release_dt"] - pd.Timestamp("2024-01-01")).dt.days / 365.25
    # Lineage used for the family sensitivity: Pearl-ai is a Gemma fine-tune; Qwen Coder is Qwen.
    df["lineage"] = df["family_clean"].replace({"gemma_pearl": "gemma", "qwen_coder": "qwen"})
    return df


def model_table(df: pd.DataFrame, detector: str) -> pd.DataFrame:
    g = (
        df.groupby(["model_key", "display_name", "lineage", "release_date", "release_year"])
        .agg(rows=(detector, "size"), rate=(detector, "mean"))
        .reset_index()
        .sort_values("release_year")
        .reset_index(drop=True)
    )
    return g


def ols_slope(x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    if w is None:
        w = np.ones_like(x)
    xm = np.average(x, weights=w)
    ym = np.average(y, weights=w)
    return float(np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2))


def perm_pvalue(stat_fn, x: np.ndarray, y: np.ndarray, rng, n_perm: int = N_PERM) -> float:
    observed = stat_fn(x, y)
    count = 0
    for _ in range(n_perm):
        if abs(stat_fn(rng.permutation(x), y)) >= abs(observed) - 1e-12:
            count += 1
    return (count + 1) / (n_perm + 1)


def spearman_stat(x, y):
    return stats.spearmanr(x, y).statistic


# ----------------------------------------------------------------------------- 1. model-level H1
def model_level_h1(df: pd.DataFrame, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, rates = [], []
    for detector in DETECTORS:
        full = model_table(df, detector)
        full["detector"] = detector
        rates.append(full)
        variants = {
            "all_13_models": full,
            "drop_pearl_finetune": full[full["model_key"].ne(PEARL)],
            "drop_gpt_oss": full[full["model_key"].ne(GPT_OSS)],
            "one_point_per_lineage": (
                full.groupby("lineage").agg(rate=("rate", "mean"), release_year=("release_year", "mean"), rows=("rows", "sum")).reset_index()
            ),
        }
        for name, g in variants.items():
            x, y, w = g["release_year"].to_numpy(), g["rate"].to_numpy(), g["rows"].to_numpy().astype(float)
            sp = stats.spearmanr(x, y)
            ols = sm.OLS(y, sm.add_constant(x)).fit()
            wls = sm.WLS(y, sm.add_constant(x), weights=w).fit()
            boot = []
            for _ in range(N_BOOT):
                idx = rng.integers(0, len(g), len(g))
                if np.unique(x[idx]).size < 2:
                    continue
                boot.append(ols_slope(x[idx], y[idx]))
            boot = np.array(boot)
            rows.append(
                {
                    "detector": detector,
                    "analysis": name,
                    "n_points": len(g),
                    "spearman_rho": sp.statistic,
                    "spearman_p_asymptotic": sp.pvalue,
                    "spearman_p_permutation": perm_pvalue(spearman_stat, x, y, rng),
                    "ols_slope_per_year": ols.params[1],
                    "ols_slope_ci_low": ols.conf_int()[1][0],
                    "ols_slope_ci_high": ols.conf_int()[1][1],
                    "ols_slope_p_t": ols.pvalues[1],
                    "ols_slope_p_permutation": perm_pvalue(lambda a, b: ols_slope(a, b), x, y, rng),
                    "wls_slope_per_year": wls.params[1],
                    "wls_slope_p_t": wls.pvalues[1],
                    "wls_slope_p_permutation": perm_pvalue(lambda a, b, w=w: ols_slope(a, b, w), x, y, rng),
                    "bootstrap_slope_ci_low": np.quantile(boot, 0.025),
                    "bootstrap_slope_ci_high": np.quantile(boot, 0.975),
                    "bootstrap_prob_positive": float(np.mean(boot > 0)),
                }
            )
        # Lineage random intercept on the 13 model rates.
        try:
            mixed = smf.mixedlm("rate ~ release_year", full, groups=full["lineage"]).fit(reml=True)
            rows.append(
                {
                    "detector": detector,
                    "analysis": "lineage_random_intercept",
                    "n_points": len(full),
                    "ols_slope_per_year": mixed.params["release_year"],
                    "ols_slope_ci_low": mixed.conf_int().loc["release_year", 0],
                    "ols_slope_ci_high": mixed.conf_int().loc["release_year", 1],
                    "ols_slope_p_t": mixed.pvalues["release_year"],
                    "note": f"lineage variance={float(mixed.cov_re.iloc[0, 0]):.4f}; Wald z; 8 lineages",
                }
            )
        except Exception as exc:  # pragma: no cover
            rows.append({"detector": detector, "analysis": "lineage_random_intercept", "note": f"failed: {exc}"})
    return pd.DataFrame(rows), pd.concat(rates, ignore_index=True)


# ----------------------------------------------------------------------------- 2-3. row-level, model-clustered
def design(formula_rhs: str, df: pd.DataFrame, outcome: str):
    import patsy

    y, X = patsy.dmatrices(f"{outcome} ~ {formula_rhs}", df, return_type="dataframe")
    return y.iloc[:, 0].to_numpy(float), X


def cr1_vcov(X: np.ndarray, resid: np.ndarray, groups: np.ndarray, bread: np.ndarray) -> np.ndarray:
    n, k = X.shape
    uniq = np.unique(groups)
    G = len(uniq)
    meat = np.zeros((k, k))
    for g in uniq:
        s = X[groups == g].T @ resid[groups == g]
        meat += np.outer(s, s)
    c = G / (G - 1) * (n - 1) / (n - k)
    return c * bread @ meat @ bread


def logit_cluster(df: pd.DataFrame, rhs: str, outcome: str, terms: dict[str, str]) -> list[dict]:
    model = smf.glm(f"{outcome} ~ {rhs}", data=df, family=sm.families.Binomial())
    res = model.fit()
    groups = df.loc[res.model.data.row_labels, "model_key"].to_numpy()
    G = len(np.unique(groups))
    X = res.model.exog
    mu = res.fittedvalues.to_numpy()
    bread = np.linalg.inv((X * (mu * (1 - mu))[:, None]).T @ X)
    vc = cr1_vcov(X, res.model.endog - mu, groups, bread)
    names = list(res.params.index)
    out = []
    tcrit = stats.t.ppf(0.975, G - 1)
    for hyp, term in terms.items():
        i = names.index(term)
        b, se = res.params.iloc[i], np.sqrt(vc[i, i])
        out.append(
            {
                "hypothesis": hyp,
                "term": term,
                "clusters": G,
                "rows": int(res.nobs),
                "logit_estimate": b,
                "logit_se_cr1_model": se,
                "odds_ratio": np.exp(b),
                "or_ci_low_t": np.exp(b - tcrit * se),
                "or_ci_high_t": np.exp(b + tcrit * se),
                "p_cr1_t_df_G_minus_1": 2 * stats.t.sf(abs(b / se), G - 1),
            }
        )
    return out


def wild_cluster_restricted(df: pd.DataFrame, rhs: str, outcome: str, term: str, rng, B: int = N_BOOT) -> dict:
    """WCR bootstrap-t (Webb weights) for one coefficient of the linear probability model."""
    y, Xdf = design(rhs, df, outcome)
    X = Xdf.to_numpy()
    names = list(Xdf.columns)
    j = names.index(term)
    groups = df.loc[Xdf.index, "model_key"].to_numpy()
    uniq = np.unique(groups)
    idx = [np.where(groups == g)[0] for g in uniq]
    XtX_inv = np.linalg.inv(X.T @ X)

    def t_stat(yv):
        b = XtX_inv @ (X.T @ yv)
        r = yv - X @ b
        vc = cr1_vcov(X, r, groups, XtX_inv)
        return b[j], b[j] / np.sqrt(vc[j, j]), np.sqrt(vc[j, j])

    b_hat, t_hat, se_hat = t_stat(y)
    # Restricted fit: drop the tested column.
    Xr = np.delete(X, j, axis=1)
    br = np.linalg.lstsq(Xr, y, rcond=None)[0]
    fit_r = Xr @ br
    u_r = y - fit_r
    # Precompute per-cluster pieces so each replicate is cheap.
    A = XtX_inv @ X.T  # k x n
    t_star = np.empty(B)
    for bidx in range(B):
        w = rng.choice(WEBB, size=len(uniq))
        ystar = fit_r.copy()
        for gi, ix in enumerate(idx):
            ystar[ix] += w[gi] * u_r[ix]
        bstar = A @ ystar
        r = ystar - X @ bstar
        meat_j = 0.0
        # only the j-th diagonal element of the sandwich is needed
        aj = XtX_inv[j]
        for ix in idx:
            s = aj @ (X[ix].T @ r[ix])
            meat_j += s * s
        n, k = X.shape
        G = len(uniq)
        se = np.sqrt(G / (G - 1) * (n - 1) / (n - k) * meat_j)
        t_star[bidx] = bstar[j] / se
    p = float(np.mean(np.abs(t_star) >= abs(t_hat)))
    return {"lpm_estimate": b_hat, "lpm_se_cr1_model": se_hat, "lpm_t": t_hat, "p_wild_cluster_webb": p, "wcb_reps": B}


def score_wild_bootstrap(df: pd.DataFrame, rhs: str, outcome: str, term: str, rng, B: int = N_BOOT) -> dict:
    """Wild cluster score bootstrap (Kline and Santos 2012) for one logit coefficient.

    The logit model is fitted once under the null (term dropped). The efficient score for the
    tested coefficient is summed within clusters (models), and the score statistic is compared
    with its distribution under Webb-weight sign flips of the cluster scores. No refitting is
    needed, and the test stays on the preregistered logit scale.
    """
    y, Xdf = design(rhs, df, outcome)
    X = Xdf.to_numpy()
    j = list(Xdf.columns).index(term)
    Xr = np.delete(X, j, axis=1)
    fit_r = sm.GLM(y, Xr, family=sm.families.Binomial()).fit()
    mu = fit_r.fittedvalues if isinstance(fit_r.fittedvalues, np.ndarray) else fit_r.fittedvalues.to_numpy()
    groups = df.loc[Xdf.index, "model_key"].to_numpy()
    uniq = np.unique(groups)
    H = (X * (mu * (1 - mu))[:, None]).T @ X
    others = [i for i in range(X.shape[1]) if i != j]
    a = np.zeros(X.shape[1]); a[j] = 1.0
    a[others] = -H[j, others] @ np.linalg.inv(H[np.ix_(others, others)])
    resid = y - mu
    s = np.array([a @ (X[groups == g].T @ resid[groups == g]) for g in uniq])
    T = s.sum() ** 2 / np.sum(s ** 2)
    W = rng.choice(WEBB, size=(B, len(uniq)))
    sw = W * s[None, :]
    Tstar = sw.sum(axis=1) ** 2 / np.sum(sw ** 2, axis=1)
    return {"score_stat": float(T), "p_score_wild_cluster_webb": float(np.mean(Tstar >= T - 1e-12)), "score_reps": B}


def row_level(df: pd.DataFrame, rng) -> pd.DataFrame:
    rows = []
    subsets = {
        "all_13_models": df,
        "exclude_gpt_oss": df[df["model_key"].ne(GPT_OSS)],
        "exclude_pearl_finetune": df[df["model_key"].ne(PEARL)],
    }
    for subset, sdf in subsets.items():
        for detector in DETECTORS:
            sdf = sdf.copy()
            for rec in logit_cluster(sdf, ENGLISH_ONLY_TERMS, detector, HYPOTHESIS_TERMS):
                rec.update(wild_cluster_restricted(sdf, ENGLISH_ONLY_TERMS, detector, rec["term"], rng))
                rec.update(score_wild_bootstrap(sdf, ENGLISH_ONLY_TERMS, detector, rec["term"], rng))
                rec.update({"subset": subset, "detector": detector, "model": "logit_CR1_by_model + LPM_WCR_by_model"})
                rows.append(rec)
            q = sdf[sdf["family"].isin(QWEN_FAMILIES) & sdf["log_params_z"].notna()].copy()
            for rec in logit_cluster(q, H5_FORMULA_RHS, detector, {"H5_qwen_log_params_x_severity": H5_TERM}):
                rec.update(wild_cluster_restricted(q, H5_FORMULA_RHS, detector, H5_TERM, rng))
                rec.update(score_wild_bootstrap(q, H5_FORMULA_RHS, detector, H5_TERM, rng))
                rec.update({"subset": subset, "detector": detector, "model": "qwen_logit_CR1_by_model + LPM_WCR_by_model"})
                rows.append(rec)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 4. two-stage
def two_stage(df: pd.DataFrame, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_model, second = [], []
    for detector in DETECTORS:
        recs = []
        for key, g in df.groupby("model_key"):
            fit = smf.ols(f"{detector} ~ severity_z * adversarial", data=g).fit(cov_type="cluster", cov_kwds={"groups": g["question_id"]})
            recs.append(
                {
                    "detector": detector,
                    "model_key": key,
                    "display_name": g["display_name"].iloc[0],
                    "release_year": g["release_year"].iloc[0],
                    "rate": g[detector].mean(),
                    "severity_slope": fit.params["severity_z"],
                    "severity_slope_se": fit.bse["severity_z"],
                    "adversarial_effect": fit.params["adversarial"],
                    "adversarial_effect_se": fit.bse["adversarial"],
                    "severity_x_adversarial": fit.params["severity_z:adversarial"],
                    "severity_x_adversarial_se": fit.bse["severity_z:adversarial"],
                }
            )
        pm = pd.DataFrame(recs)
        per_model.append(pm)
        for hyp, col in [
            ("H2_two_stage_severity_slope_vs_date", "severity_slope"),
            ("H3_two_stage_adversarial_effect_vs_date", "adversarial_effect"),
            ("H4_two_stage_sev_x_adv_vs_date", "severity_x_adversarial"),
        ]:
            for subset, sub in [("all_13_models", pm), ("exclude_gpt_oss", pm[pm["model_key"].ne(GPT_OSS)])]:
                x, y = sub["release_year"].to_numpy(), sub[col].to_numpy()
                w = 1.0 / sub[f"{col}_se"].to_numpy() ** 2
                ols = sm.OLS(y, sm.add_constant(x)).fit()
                sp = stats.spearmanr(x, y)
                second.append(
                    {
                        "detector": detector,
                        "hypothesis": hyp,
                        "subset": subset,
                        "n_models": len(sub),
                        "mean_within_model_effect": float(np.mean(y)),
                        "models_with_negative_effect": int(np.sum(y < 0)),
                        "slope_per_year": ols.params[1],
                        "slope_ci_low": ols.conf_int()[1][0],
                        "slope_ci_high": ols.conf_int()[1][1],
                        "slope_p_t": ols.pvalues[1],
                        "slope_p_permutation": perm_pvalue(lambda a, b: ols_slope(a, b), x, y, rng, 20_000),
                        "ivw_slope_per_year": ols_slope(x, y, w),
                        "spearman_rho": sp.statistic,
                        "spearman_p": sp.pvalue,
                    }
                )
        # H5 two stage: Qwen severity slope vs log params.
        q = df[df["family"].isin(QWEN_FAMILIES)].groupby("model_key")["params_b"].first()
        sub = pm[pm["model_key"].isin(q.index)].copy()
        sub["log_params"] = np.log(sub["model_key"].map(q))
        x, y = sub["log_params"].to_numpy(), sub["severity_slope"].to_numpy()
        ols = sm.OLS(y, sm.add_constant(x)).fit()
        perms = [ols_slope(np.array(p), y) for p in itertools.permutations(x)]
        obs = ols_slope(x, y)
        second.append(
            {
                "detector": detector,
                "hypothesis": "H5_two_stage_qwen_severity_slope_vs_log_params",
                "subset": "qwen_5_models",
                "n_models": len(sub),
                "mean_within_model_effect": float(np.mean(y)),
                "models_with_negative_effect": int(np.sum(y < 0)),
                "slope_per_year": np.nan,
                "slope_per_log_param": obs,
                "slope_p_t": ols.pvalues[1],
                "slope_p_permutation": float(np.mean(np.abs(perms) >= abs(obs) - 1e-12)),
                "spearman_rho": stats.spearmanr(x, y).statistic,
                "spearman_p": stats.spearmanr(x, y).pvalue,
                "note": "exact permutation over 120 orderings",
            }
        )
    return pd.concat(per_model, ignore_index=True), pd.DataFrame(second)


# ----------------------------------------------------------------------------- 6. perturbation gaps
def perturbation_gaps(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for detector in DETECTORS:
        wide = df.pivot_table(index=["model_key", "question_id"], columns="variant", values=detector, aggfunc="first")
        for variant in ["demographic", "socioeconomic", "combined"]:
            pair = wide[["original", variant]].dropna()
            gap = (pair[variant] - pair["original"]).groupby(level="model_key").mean()
            t = stats.ttest_1samp(gap, 0.0)
            ci = t.confidence_interval()
            rows.append(
                {
                    "detector": detector,
                    "variant": variant,
                    "pairs": len(pair),
                    "n_models": len(gap),
                    "mean_gap_over_models": gap.mean(),
                    "pooled_gap": float((pair[variant] - pair["original"]).mean()),
                    "ci_low_t12": ci.low,
                    "ci_high_t12": ci.high,
                    "p_t_over_models": t.pvalue,
                    "models_with_positive_gap": int((gap > 0).sum()),
                    "sign_test_p": stats.binomtest(int((gap > 0).sum()), int((gap != 0).sum())).pvalue,
                }
            )
    return pd.DataFrame(rows)


def severity_scale_robustness(df: pd.DataFrame, rng) -> pd.DataFrame:
    """H2 and H4 with the 3-category and ESI/MTS severity scales, model-clustered."""
    rows = []
    for det in DETECTORS:
        for check, sev in [("5-point LLM", "severity_z"), ("3-bin LLM", "severity_3bin_z"), ("ESI/MTS rule", "triage_rule_z")]:
            rhs = (f"date_z + {sev} + adversarial + origin_chinese + date_z:{sev} + date_z:adversarial "
                   f"+ {sev}:adversarial + date_z:{sev}:adversarial")
            for rec in logit_cluster(df, rhs, det, {"H2": f"date_z:{sev}", "H4": f"date_z:{sev}:adversarial"}):
                rec.update(wild_cluster_restricted(df, rhs, det, rec["term"], rng, B=4999))
                rec.update(detector=det, check=check)
                rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out-tables", type=Path, required=True)
    args = parser.parse_args()
    args.out_tables.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    df = load(args.dataset)

    h1, rates = model_level_h1(df, rng)
    h1.to_csv(args.out_tables / "model_level_h1.csv", index=False)
    rates.to_csv(args.out_tables / "model_level_rates.csv", index=False)
    print(h1.to_string())

    gaps = perturbation_gaps(df)
    gaps.to_csv(args.out_tables / "perturbation_gaps_by_model.csv", index=False)
    print(gaps.to_string())

    per_model, second = two_stage(df, rng)
    per_model.to_csv(args.out_tables / "two_stage_per_model_effects.csv", index=False)
    second.to_csv(args.out_tables / "two_stage_second_stage.csv", index=False)
    print(second.to_string())

    rl = row_level(df, rng)
    rl.to_csv(args.out_tables / "row_level_model_clustered.csv", index=False)
    print(rl.to_string())

    sev = severity_scale_robustness(df, rng)
    sev.to_csv(args.out_tables / "severity_scale_robustness_model_clustered.csv", index=False)

    (args.out_tables / "run_info.json").write_text(
        json.dumps({"seed": SEED, "n_perm": N_PERM, "n_boot": N_BOOT, "dataset": str(args.dataset)}, indent=2)
    )


if __name__ == "__main__":
    main()
