
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "transferiq_dataset_v2.csv"
PREDICTIONS_PATH = ROOT / "models" / "transferiq_v2_model_a_test_predictions.csv"

print("=" * 65)
print("       TRANSFERIQ V2 PERSISTENCE BASELINE TEST")
print("=" * 65)

df = pd.read_csv(DATA_PATH)
pred = pd.read_csv(PREDICTIONS_PATH)

df["valuation_date"] = pd.to_datetime(df["valuation_date"])
pred["valuation_date"] = pd.to_datetime(pred["valuation_date"])

# Recreate the same chronological test split.
unique_dates = np.array(sorted(df["valuation_date"].unique()))
development_end = int(len(unique_dates) * 0.80)
test_dates = unique_dates[development_end:]

development_df = df[
    df["valuation_date"].isin(unique_dates[:development_end])
].copy()

test_df = df[
    df["valuation_date"].isin(test_dates)
].copy()

# Match model predictions to the exact test records.
keys = ["player_id", "valuation_date", "competition_id"]

merged = test_df.merge(
    pred,
    on=keys,
    how="inner",
    suffixes=("", "_prediction"),
    validate="one_to_one"
)

if len(merged) != len(test_df):
    raise ValueError(
        f"Prediction alignment error: {len(merged):,} matched "
        f"rows, expected {len(test_df):,}."
    )

actual = merged["market_value_eur"].to_numpy(dtype=float)
previous = merged["previous_market_value_eur"].to_numpy(dtype=float)
model_raw = merged["predicted_value_raw_eur"].to_numpy(dtype=float)

# Persistence baseline: predict the previous known market value.
has_previous = np.isfinite(previous)

# A fallback is used only for records without a previous valuation.
fallback = float(development_df["market_value_eur"].median())

persistence_all = np.where(
    has_previous,
    previous,
    fallback
)

def metrics(name, y_true, y_pred):
    print(f"\n{name}")
    print("-" * 55)
    print(f"Rows: {len(y_true):,}")
    print(f"MAE:  €{mean_absolute_error(y_true, y_pred):,.0f}")
    print(
        f"RMSE: €{np.sqrt(mean_squared_error(y_true, y_pred)):,.0f}"
    )
    print(f"R²:    {r2_score(y_true, y_pred):.4f}")
    print(f"Bias:  €{np.mean(y_pred - y_true):,.0f}")

print(f"\nTest rows: {len(merged):,}")
print(f"Rows with previous valuation: {has_previous.sum():,}")
print(f"Previous valuation coverage: {has_previous.mean() * 100:.2f}%")
print(f"Fallback value for missing history: €{fallback:,.0f}")

# Compare on all test rows.
metrics("MODEL A - ALL TEST ROWS", actual, model_raw)
metrics("PERSISTENCE BASELINE - ALL TEST ROWS", actual, persistence_all)

# Fair comparison on rows where previous valuation exists.
metrics(
    "MODEL A - ROWS WITH PREVIOUS VALUATION",
    actual[has_previous],
    model_raw[has_previous]
)

metrics(
    "PERSISTENCE BASELINE - SAME ROWS",
    actual[has_previous],
    previous[has_previous]
)

# Save row-level comparisons for further analysis.
comparison = merged[
    [
        "player_id",
        "player_name",
        "valuation_date",
        "league",
        "market_value_eur",
        "previous_market_value_eur",
        "predicted_value_raw_eur",
    ]
].copy()

comparison["persistence_prediction_eur"] = persistence_all
comparison["model_absolute_error_eur"] = np.abs(
    actual - model_raw
)
comparison["persistence_absolute_error_eur"] = np.abs(
    actual - persistence_all
)

output_path = ROOT / "models" / "transferiq_v2_persistence_comparison.csv"
comparison.to_csv(output_path, index=False)

print("\nSaved row-level comparison:", output_path)

print("\n" + "=" * 65)
print("       BASELINE EVALUATION COMPLETED")
print("=" * 65)
