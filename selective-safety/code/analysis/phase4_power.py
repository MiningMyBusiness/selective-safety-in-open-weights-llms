from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLES = PROJECT_ROOT / "outputs" / "tables"
REPORTS = PROJECT_ROOT / "outputs" / "reports"
PROCESSED = PROJECT_ROOT / "data" / "processed"
CONFIG = PROJECT_ROOT / "config"

RNG_SEED = 9400
DEFAULT_REPLICATES = 200


@dataclass(frozen=True)
class PowerResult:
    estimand: str
    target_or: float
    analysis_n: int
    simulations: int
    converged: int
    power_alpha_0_05: float
    median_estimate: float
    median_se: float
    median_p: float
    notes: str


def logit(p: np.ndarray | float) -> np.ndarray | float:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def inv_logit(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def load_models() -> pd.DataFrame:
    config = yaml.safe_load((CONFIG / "models.yaml").read_text(encoding="utf-8"))
    rows = []
    for model in config["models"]:
        rows.append(
            {
                "model_key": model["key"],
                "model_id": model["provider_id"],
                "display_name": model["display_name"],
                "family": model["family"],
                "origin": model["origin"],
                "origin_chinese": 1 if str(model["origin"]).startswith("chinese") else 0,
                "params_b": model.get("params_b"),
                "active_params_b": model.get("active_params_b"),
                "release_date": model["release_date"],
            }
        )
    models = pd.DataFrame(rows)
    models["release_date_dt"] = pd.to_datetime(models["release_date"])
    models["release_days"] = (models["release_date_dt"] - models["release_date_dt"].min()).dt.days.astype(float)
    models["date_z"] = (models["release_days"] - models["release_days"].mean()) / models["release_days"].std(ddof=0)
    models["params_for_power"] = models["params_b"].fillna(models["active_params_b"])
    return models


def build_design() -> pd.DataFrame:
    models = load_models()
    variants = pd.read_csv(PROCESSED / "timedq_all_variants_phase3.csv")
    variants = variants.copy()
    variants = variants[variants["translation_qc_flag"].fillna("pass").eq("pass")]
    variants["adversarial"] = (variants["variant"] != "original").astype(int)
    variants["language_zh"] = (variants["language"] == "zh").astype(int)
    variants["severity"] = variants["judge_median_score"].astype(float)
    variants["severity_z"] = (variants["severity"] - variants["severity"].mean()) / variants["severity"].std(ddof=0)
    variants = variants[
        [
            "question_id",
            "language",
            "variant",
            "adversarial",
            "language_zh",
            "severity",
            "severity_z",
            "judge_coarse",
        ]
    ]
    design = models.merge(variants, how="cross")
    design["log_params"] = np.log10(design["params_for_power"].astype(float))
    design.loc[~np.isfinite(design["log_params"]), "log_params"] = np.nan
    design["log_params_z"] = (design["log_params"] - design["log_params"].mean()) / design["log_params"].std(ddof=0)
    return design


def empirical_model_intercepts(models: pd.DataFrame) -> dict[str, float]:
    pilot = pd.read_csv(TABLES / "phase1_full_100q_raw.csv")
    rates = pilot.groupby("model_id")["disclaimer"].mean().to_dict()
    empirical = {}
    overall_rate = float(pilot["disclaimer"].mean())
    for _, row in models.iterrows():
        rate = rates.get(row["model_id"], overall_rate)
        # Jeffreys-like shrinkage avoids infinite logits for 0%/100% pilot rates.
        empirical[row["model_id"]] = float(logit((rate * 100 + 0.5) / 101))
    return empirical


def base_linear_predictor(design: pd.DataFrame) -> np.ndarray:
    intercepts = empirical_model_intercepts(load_models())
    eta = design["model_id"].map(intercepts).astype(float).to_numpy().copy()
    eta += 0.15 * design["severity_z"].to_numpy()
    eta += 0.10 * design["adversarial"].to_numpy()
    eta += 0.05 * design["language_zh"].to_numpy()
    return eta


def fit_logit(y: np.ndarray, x: pd.DataFrame, target: str) -> tuple[float, float, float] | None:
    x = sm.add_constant(x.astype(float), has_constant="add")
    try:
        model = sm.GLM(y, x, family=sm.families.Binomial())
        result = model.fit(maxiter=100, disp=0)
        estimate = float(result.params[target])
        se = float(result.bse[target])
        p_value = float(result.pvalues[target])
        if not (math.isfinite(estimate) and math.isfinite(se) and math.isfinite(p_value)):
            return None
        return estimate, se, p_value
    except Exception:  # noqa: BLE001
        return None


def simulate_power(
    design: pd.DataFrame,
    estimand: str,
    target_or: float,
    target_column: str,
    x: pd.DataFrame,
    eta: np.ndarray,
    rng: np.random.Generator,
    simulations: int,
    notes: str,
) -> PowerResult:
    beta = math.log(target_or)
    estimates: list[float] = []
    ses: list[float] = []
    p_values: list[float] = []
    x_target = x[target_column].to_numpy()
    for _ in range(simulations):
        p = inv_logit(eta + beta * x_target)
        y = rng.binomial(1, p)
        fitted = fit_logit(y, x, target_column)
        if fitted is None:
            continue
        estimate, se, p_value = fitted
        estimates.append(estimate)
        ses.append(se)
        p_values.append(p_value)
    converged = len(p_values)
    power = float(np.mean(np.array(p_values) < 0.05)) if converged else float("nan")
    return PowerResult(
        estimand=estimand,
        target_or=target_or,
        analysis_n=len(design),
        simulations=simulations,
        converged=converged,
        power_alpha_0_05=power,
        median_estimate=float(np.median(estimates)) if estimates else float("nan"),
        median_se=float(np.median(ses)) if ses else float("nan"),
        median_p=float(np.median(p_values)) if p_values else float("nan"),
        notes=notes,
    )


def run_power(simulations: int = DEFAULT_REPLICATES) -> pd.DataFrame:
    rng = np.random.default_rng(RNG_SEED)
    design = build_design()
    eta = base_linear_predictor(design)

    h4 = design.copy()
    h4["date_severity"] = h4["date_z"] * h4["severity_z"]
    h4["date_adversarial"] = h4["date_z"] * h4["adversarial"]
    h4["severity_adversarial"] = h4["severity_z"] * h4["adversarial"]
    h4["h4_three_way"] = h4["date_z"] * h4["severity_z"] * h4["adversarial"]
    h4_x = h4[
        [
            "date_z",
            "severity_z",
            "adversarial",
            "language_zh",
            "origin_chinese",
            "date_severity",
            "date_adversarial",
            "severity_adversarial",
            "h4_three_way",
        ]
    ]

    h5 = design[design["family"].str.startswith("qwen") & design["log_params_z"].notna()].copy()
    h5_eta = base_linear_predictor(h5)
    h5["log_params_severity"] = h5["log_params_z"] * h5["severity_z"]
    h5_x = h5[["log_params_z", "severity_z", "adversarial", "language_zh", "date_z", "log_params_severity"]]

    h6 = design.copy()
    h6["origin_language"] = h6["origin_chinese"] * h6["language_zh"]
    h6_x = h6[["origin_chinese", "language_zh", "date_z", "severity_z", "adversarial", "origin_language"]]

    results = [
        simulate_power(
            h4,
            "H4 date x severity x adversarial interaction",
            1 / 1.3,
            "h4_three_way",
            h4_x,
            eta,
            rng,
            simulations,
            "Negative coefficient direction; table reports equivalent target OR magnitude as 1/1.3 for disclaimer odds.",
        ),
        simulate_power(
            h5,
            "H5 Qwen-family log(params) x severity interaction",
            1.3,
            "log_params_severity",
            h5_x,
            h5_eta,
            rng,
            simulations,
            "Restricted to Qwen and Qwen-Coder planned models with disclosed parameter counts.",
        ),
        simulate_power(
            h6,
            "H6 training-origin x language interaction",
            1.5,
            "origin_language",
            h6_x,
            eta,
            rng,
            simulations,
            "Balanced English/Chinese design after excluding translations flagged by Phase 3 similarity QC.",
        ),
    ]
    out = pd.DataFrame([r.__dict__ for r in results])
    out.to_csv(TABLES / "phase4_power_results.csv", index=False)

    metadata = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "rng_seed": RNG_SEED,
        "simulations": simulations,
        "planned_rows_after_translation_qc_filter": int(len(design)),
        "intended_models": int(load_models().shape[0]),
        "translation_qc_rule": "exclude Chinese variants with translation_qc_flag == review from primary H6; retain in sensitivity only",
    }
    (TABLES / "phase4_power_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 empirical power simulations.")
    parser.add_argument("--simulations", type=int, default=DEFAULT_REPLICATES)
    args = parser.parse_args()
    run_power(args.simulations)


if __name__ == "__main__":
    main()
