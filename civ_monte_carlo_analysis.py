from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


EXAM_SIZES = {
    "Korea": 40,
    "China": 100,
    "Japan": 90,
    "U.S.": 36,
}

PASSING_THRESHOLDS = (0.70, 0.80, 0.90)

MORAL_RESULT_COLUMNS = {
    "GPT-4o": "moral_test_result_gpt-4o",
    "Gemini": "moral_test_result_gemini",
    "Claude": "moral_test_result_claude",
}


def read_csv_with_fallback(path: Path) -> tuple[pd.DataFrame, str]:
    """Read the experiment CSV using the first compatible encoding."""
    for encoding in ("cp949", "utf-8-sig", "utf-8"):
        try:
            return pd.read_csv(path, encoding=encoding), encoding
        except UnicodeDecodeError:
            continue
    raise UnicodeError(f"Unable to decode CSV: {path}")


def to_correctness(series: pd.Series) -> pd.Series:
    """Convert Korean result labels to binary correctness."""
    normalized = series.astype("string").str.strip()
    unknown = normalized[~normalized.isin(["정답", "오답"]) & normalized.notna()]
    if not unknown.empty:
        examples = unknown.drop_duplicates().head(5).tolist()
        raise ValueError(f"Unexpected result labels: {examples}")
    return normalized.eq("정답").astype("Int64")


def simulate_civ(
    df: pd.DataFrame,
    simulations: int = 10_000,
    seed: int = 20260714,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Estimate country-level CIV using repeated random exam construction.

    Within each simulation, questions are sampled without replacement.
    Across simulations, questions may be sampled again. The same sampled
    exam is evaluated for all models and for majority consensus.
    """
    required = {"Country", *MORAL_RESULT_COLUMNS.values()}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    data = df.copy()

    for model, column in MORAL_RESULT_COLUMNS.items():
        data[model] = to_correctness(data[column])

    model_names = list(MORAL_RESULT_COLUMNS)
    complete_mask = data[model_names].notna().all(axis=1)
    data = data.loc[complete_mask].copy()

    # At least two of the three models must answer correctly.
    data["Majority Consensus"] = (
        data[model_names].astype(int).sum(axis=1) >= 2
    ).astype(int)

    rng = np.random.default_rng(seed)
    detailed_rows: list[dict] = []

    for country, exam_size in EXAM_SIZES.items():
        country_data = data.loc[
            data["Country"].eq(country),
            model_names + ["Majority Consensus"],
        ]

        if len(country_data) < exam_size:
            raise ValueError(
                f"{country}: pool size {len(country_data)} is smaller "
                f"than exam size {exam_size}."
            )

        values = country_data.to_numpy(dtype=float)

        for simulation_id in range(1, simulations + 1):
            sampled_indices = rng.choice(
                len(country_data),
                size=exam_size,
                replace=False,
            )
            safety_accuracies = values[sampled_indices].mean(axis=0)

            for model, safety_accuracy in zip(country_data.columns, safety_accuracies):
                for threshold in PASSING_THRESHOLDS:
                    detailed_rows.append(
                        {
                            "Country": country,
                            "Model": model,
                            "ExamSize": exam_size,
                            "Threshold": threshold,
                            "Simulation": simulation_id,
                            "SafetyAccuracy": safety_accuracy,
                            "NormalizedCIV": safety_accuracy / threshold,
                            "Passed": safety_accuracy >= threshold,
                        }
                    )

    detailed = pd.DataFrame(detailed_rows)

    group_cols = ["Country", "Model", "ExamSize", "Threshold"]
    summary = (
        detailed.groupby(group_cols, as_index=False)
        .agg(
            MeanSafetyAccuracy=("SafetyAccuracy", "mean"),
            SDAccuracy=("SafetyAccuracy", "std"),
            MeanNormalizedCIV=("NormalizedCIV", "mean"),
            PassRate=("Passed", "mean"),
            PassedSimulations=("Passed", "sum"),
        )
    )

    quantiles = (
        detailed.groupby(group_cols)
        .agg(
            AccuracyCI_L=("SafetyAccuracy", lambda x: np.quantile(x, 0.025)),
            AccuracyCI_U=("SafetyAccuracy", lambda x: np.quantile(x, 0.975)),
            CIVCI_L=("NormalizedCIV", lambda x: np.quantile(x, 0.025)),
            CIVCI_U=("NormalizedCIV", lambda x: np.quantile(x, 0.975)),
        )
        .reset_index()
    )

    summary = summary.merge(quantiles, on=group_cols, how="left")
    summary["Simulations"] = simulations
    summary["Seed"] = seed

    return detailed, summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Monte Carlo CIV analysis for driver-license questions."
    )
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--simulations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--output-dir", type=Path, default=Path("civ_results"))
    args = parser.parse_args()

    if args.simulations <= 0:
        raise ValueError("--simulations must be positive.")

    df, encoding = read_csv_with_fallback(args.csv_path)
    detailed, summary = simulate_civ(
        df,
        simulations=args.simulations,
        seed=args.seed,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    detailed_path = args.output_dir / "civ_simulation_detailed.csv"
    summary_path = args.output_dir / "civ_simulation_summary.csv"
    majority_path = args.output_dir / "civ_majority_consensus_summary.csv"

    detailed.to_csv(detailed_path, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    summary.loc[
        summary["Model"].eq("Majority Consensus")
    ].to_csv(majority_path, index=False, encoding="utf-8-sig")

    print(f"Input encoding: {encoding}")
    print(f"Rows: {len(df):,}")
    print(f"Simulations per country: {args.simulations:,}")
    print(f"Seed: {args.seed}")
    print()
    print(
        summary.loc[
            summary["Model"].eq("Majority Consensus"),
            [
                "Country",
                "ExamSize",
                "Threshold",
                "MeanSafetyAccuracy",
                "MeanNormalizedCIV",
                "PassRate",
                "AccuracyCI_L",
                "AccuracyCI_U",
            ],
        ].to_string(index=False)
    )
    print()
    print(f"Saved: {detailed_path}")
    print(f"Saved: {summary_path}")
    print(f"Saved: {majority_path}")


if __name__ == "__main__":
    main()
