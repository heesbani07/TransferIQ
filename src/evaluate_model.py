
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "transferiq_dataset.csv"
MODEL_PATH = ROOT / "models" / "transferiq_calibrated_model.joblib"
METADATA_PATH = ROOT / "models" / "calibrated_model_metadata.json"

OUTPUT_DIR = ROOT / "models"
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# 2. FEATURES
# ============================================================

NUMERIC_FEATURES = [
    "age",
    "height_in_cm",
    "appearances_90d",
    "appearances_180d",
    "goals_90d",
    "assists_90d",
    "minutes_90d",
    "goals_180d",
    "assists_180d",
    "minutes_180d",
    "yellow_cards_180d",
    "red_cards_180d",
    "goals_per90_180d",
    "assists_per90_180d",
]

CATEGORICAL_FEATURES = [
    "position",
    "sub_position",
    "league",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET = "market_value_eur"


# ============================================================
# 3. METRIC FUNCTION
# ============================================================

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    bias = np.mean(predicted - actual)

    return {
        "records": len(actual),
        "MAE_EUR": mae,
        "RMSE_EUR": rmse,
        "R2": r2,
        "average_bias_EUR": bias,
        "actual_average_EUR": np.mean(actual),
        "predicted_average_EUR": np.mean(predicted),
    }


# ============================================================
# 4. LOAD DATA
# ============================================================

print("=" * 65)
print("       TRANSFERIQ CALIBRATED MODEL EVALUATION")
print("=" * 65)

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

df["valuation_date"] = pd.to_datetime(
    df["valuation_date"],
    errors="coerce"
)

df = df.dropna(
    subset=["valuation_date", TARGET]
).copy()

df = df[df[TARGET] > 0].copy()

df = df.sort_values(
    ["valuation_date", "player_id"]
).reset_index(drop=True)

print(f"Dataset records: {len(df):,}")


# ============================================================
# 5. RECREATE THE CHRONOLOGICAL TEST SPLIT
# ============================================================

print("\nRecreating chronological test split...")

unique_dates = np.sort(
    df["valuation_date"].unique()
)

split_index = int(len(unique_dates) * 0.80)

test_start_date = unique_dates[split_index]

test_df = df[
    df["valuation_date"] >= test_start_date
].copy()

print(f"Test records: {len(test_df):,}")
print(f"Test begins:  {test_start_date}")


# ============================================================
# 6. LOAD CALIBRATED MODEL AND METADATA
# ============================================================

print("\nLoading calibrated model...")

model = joblib.load(MODEL_PATH)

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

smearing_factor = float(metadata["smearing_factor"])

print(f"Smearing factor: {smearing_factor:.6f}")


# ============================================================
# 7. GENERATE PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

X_test = test_df[FEATURES].copy()

actual = test_df[TARGET].to_numpy()

# Model predicts logarithmic market value.
predicted_log = model.predict(X_test)

# Original predictions without calibration.
predicted_raw = np.maximum(
    0,
    np.expm1(predicted_log)
)

# Duan smearing correction.
predicted_calibrated = np.maximum(
    0,
    np.exp(predicted_log) * smearing_factor - 1
)

predictions = test_df[
    [
        "player_id",
        "player_name",
        "valuation_date",
        "league",
        TARGET,
    ]
].copy()

predictions["predicted_raw_eur"] = predicted_raw

predictions["predicted_calibrated_eur"] = (
    predicted_calibrated
)

predictions["prediction_error_eur"] = (
    predicted_calibrated - actual
)

predictions["absolute_error_eur"] = np.abs(
    predictions["prediction_error_eur"]
)

predictions.to_csv(
    OUTPUT_DIR / "calibrated_evaluation_predictions.csv",
    index=False
)


# ============================================================
# 8. OVERALL PERFORMANCE
# ============================================================

print("\n" + "=" * 65)
print("OVERALL TEST PERFORMANCE")
print("=" * 65)

raw_metrics = calculate_metrics(
    actual,
    predicted_raw
)

calibrated_metrics = calculate_metrics(
    actual,
    predicted_calibrated
)

comparison = pd.DataFrame(
    [
        {"Model": "Without calibration", **raw_metrics},
        {"Model": "With smearing correction", **calibrated_metrics},
    ]
)

print(
    comparison.to_string(
        index=False,
        formatters={
            "MAE_EUR": "€{:,.0f}".format,
            "RMSE_EUR": "€{:,.0f}".format,
            "R2": "{:.4f}".format,
            "average_bias_EUR": "€{:,.0f}".format,
            "actual_average_EUR": "€{:,.0f}".format,
            "predicted_average_EUR": "€{:,.0f}".format,
        }
    )
)

comparison.to_csv(
    OUTPUT_DIR / "calibrated_overall_metrics.csv",
    index=False
)


# ============================================================
# 9. PERFORMANCE BY LEAGUE
# ============================================================

print("\n" + "=" * 65)
print("PERFORMANCE BY LEAGUE")
print("=" * 65)

league_results = []

for league, group in predictions.groupby("league"):

    metrics = calculate_metrics(
        group[TARGET].to_numpy(),
        group["predicted_calibrated_eur"].to_numpy()
    )

    metrics["league"] = league

    league_results.append(metrics)

league_results = pd.DataFrame(league_results)

league_results = league_results.sort_values(
    "MAE_EUR"
)

print(
    league_results[
        [
            "league",
            "records",
            "MAE_EUR",
            "RMSE_EUR",
            "R2",
            "average_bias_EUR",
            "actual_average_EUR",
            "predicted_average_EUR",
        ]
    ].to_string(
        index=False,
        formatters={
            "MAE_EUR": "€{:,.0f}".format,
            "RMSE_EUR": "€{:,.0f}".format,
            "R2": "{:.4f}".format,
            "average_bias_EUR": "€{:,.0f}".format,
            "actual_average_EUR": "€{:,.0f}".format,
            "predicted_average_EUR": "€{:,.0f}".format,
        }
    )
)

league_results.to_csv(
    OUTPUT_DIR / "calibrated_evaluation_by_league.csv",
    index=False
)


# ============================================================
# 10. PERFORMANCE BY MARKET VALUE
# ============================================================

print("\n" + "=" * 65)
print("PERFORMANCE BY MARKET VALUE")
print("=" * 65)

bins = [
    0,
    500_000,
    1_000_000,
    5_000_000,
    20_000_000,
    50_000_000,
    np.inf,
]

labels = [
    "Under €500K",
    "€500K–€1M",
    "€1M–€5M",
    "€5M–€20M",
    "€20M–€50M",
    "Over €50M",
]

predictions["value_category"] = pd.cut(
    predictions[TARGET],
    bins=bins,
    labels=labels,
    right=False
)

value_results = []

for category, group in predictions.groupby(
    "value_category",
    observed=False
):

    if len(group) == 0:
        continue

    metrics = calculate_metrics(
        group[TARGET].to_numpy(),
        group["predicted_calibrated_eur"].to_numpy()
    )

    metrics["value_category"] = str(category)

    value_results.append(metrics)

value_results = pd.DataFrame(value_results)

print(
    value_results[
        [
            "value_category",
            "records",
            "MAE_EUR",
            "RMSE_EUR",
            "R2",
            "average_bias_EUR",
            "actual_average_EUR",
            "predicted_average_EUR",
        ]
    ].to_string(
        index=False,
        formatters={
            "MAE_EUR": "€{:,.0f}".format,
            "RMSE_EUR": "€{:,.0f}".format,
            "R2": "{:.4f}".format,
            "average_bias_EUR": "€{:,.0f}".format,
            "actual_average_EUR": "€{:,.0f}".format,
            "predicted_average_EUR": "€{:,.0f}".format,
        }
    )
)

value_results.to_csv(
    OUTPUT_DIR / "calibrated_evaluation_by_value.csv",
    index=False
)


# ============================================================
# 11. ACTUAL VS PREDICTED SCATTER PLOT
# ============================================================

print("\nCreating visualizations...")

# Sample large datasets to keep the chart readable.
plot_data = predictions.sample(
    n=min(10_000, len(predictions)),
    random_state=42
)

plt.figure(figsize=(10, 8))

plt.scatter(
    plot_data[TARGET],
    plot_data["predicted_calibrated_eur"],
    alpha=0.25,
    s=12
)

maximum = max(
    plot_data[TARGET].max(),
    plot_data["predicted_calibrated_eur"].max()
)

plt.plot(
    [1, maximum],
    [1, maximum],
    linestyle="--",
    label="Perfect predictions"
)

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Actual Market Value (EUR)")
plt.ylabel("Predicted Market Value (EUR)")

plt.title("TransferIQ: Actual vs Predicted Market Values")

plt.legend()
plt.grid(True, alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "calibrated_actual_vs_predicted.png",
    dpi=300
)

plt.close()


# ============================================================
# 12. LEAGUE ACTUAL VS PREDICTED AVERAGES
# ============================================================

league_plot = league_results.set_index("league")[
    [
        "actual_average_EUR",
        "predicted_average_EUR",
    ]
]

league_plot.plot(
    kind="bar",
    figsize=(11, 6)
)

plt.ylabel("Average Market Value (EUR)")
plt.title("Actual vs Predicted Average Market Value by League")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "calibrated_league_comparison.png",
    dpi=300
)

plt.close()


# ============================================================
# 13. COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("CALIBRATED EVALUATION COMPLETED")
print("=" * 65)

print("\nFiles created in models/:")

print("- calibrated_evaluation_predictions.csv")
print("- calibrated_overall_metrics.csv")
print("- calibrated_evaluation_by_league.csv")
print("- calibrated_evaluation_by_value.csv")
print("- calibrated_actual_vs_predicted.png")
print("- calibrated_league_comparison.png")

print("\nTransferIQ evaluation finished successfully.")
