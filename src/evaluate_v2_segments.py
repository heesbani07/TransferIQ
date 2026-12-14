
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    ROOT / "models" / "transferiq_v2_persistence_comparison.csv"
)

OUTPUT_DIR = ROOT / "models"

print("=" * 65)
print("       TRANSFERIQ V2 SEGMENT EVALUATION")
print("=" * 65)

df = pd.read_csv(INPUT_PATH)

# Market-value categories based on actual target value.
bins = [
    0,
    500_000,
    1_000_000,
    5_000_000,
    20_000_000,
    50_000_000,
    np.inf
]

labels = [
    "Under €500K",
    "€500K–€1M",
    "€1M–€5M",
    "€5M–€20M",
    "€20M–€50M",
    "Over €50M"
]

df["value_category"] = pd.cut(
    df["market_value_eur"],
    bins=bins,
    labels=labels,
    right=False
)


def calculate_metrics(group, prediction_column):

    actual = group["market_value_eur"].to_numpy(dtype=float)
    predicted = group[prediction_column].to_numpy(dtype=float)

    absolute_errors = np.abs(actual - predicted)

    return {
        "Rows": len(group),
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted) if len(group) > 1 else np.nan,
        "Bias": np.mean(predicted - actual),
        "WAPE_pct": (
            absolute_errors.sum() / np.abs(actual).sum() * 100
        ),
    }


results = []

# ------------------------------------------------------------
# 1. PERFORMANCE BY LEAGUE
# ------------------------------------------------------------

print("\nEvaluating performance by league...")

for league, group in df.groupby("league", observed=True):

    for model_name, prediction_column in [
        ("TransferIQ V2 Model A", "predicted_value_raw_eur"),
        ("Persistence Baseline", "persistence_prediction_eur"),
    ]:

        metrics = calculate_metrics(group, prediction_column)

        results.append({
            "Segment_Type": "League",
            "Segment": league,
            "Model": model_name,
            **metrics
        })


# ------------------------------------------------------------
# 2. PERFORMANCE BY MARKET-VALUE CATEGORY
# ------------------------------------------------------------

print("Evaluating performance by market-value category...")

for category, group in df.groupby("value_category", observed=True):

    for model_name, prediction_column in [
        ("TransferIQ V2 Model A", "predicted_value_raw_eur"),
        ("Persistence Baseline", "persistence_prediction_eur"),
    ]:

        metrics = calculate_metrics(group, prediction_column)

        results.append({
            "Segment_Type": "Market Value",
            "Segment": str(category),
            "Model": model_name,
            **metrics
        })


# ------------------------------------------------------------
# 3. SAVE RESULTS
# ------------------------------------------------------------

results_df = pd.DataFrame(results)

output_path = OUTPUT_DIR / "transferiq_v2_segment_evaluation.csv"

results_df.to_csv(output_path, index=False)


# ------------------------------------------------------------
# 4. DISPLAY RESULTS
# ------------------------------------------------------------

for segment_type in ["League", "Market Value"]:

    print("\n" + "=" * 65)
    print(f"       PERFORMANCE BY {segment_type.upper()}")
    print("=" * 65)

    subset = results_df[
        results_df["Segment_Type"] == segment_type
    ]

    for segment in subset["Segment"].unique():

        segment_rows = subset[
            subset["Segment"] == segment
        ]

        print(f"\n{segment}")
        print("-" * 55)

        for _, row in segment_rows.iterrows():

            print(f"\n{row['Model']}")
            print(f"Rows:  {row['Rows']:,}")
            print(f"MAE:   €{row['MAE']:,.0f}")
            print(f"RMSE:  €{row['RMSE']:,.0f}")
            print(f"R²:    {row['R2']:.4f}")
            print(f"Bias:  €{row['Bias']:,.0f}")
            print(f"WAPE:  {row['WAPE_pct']:.2f}%")


print("\n" + "=" * 65)
print("       SEGMENT EVALUATION COMPLETED")
print("=" * 65)

print("\nSaved results:", output_path)
