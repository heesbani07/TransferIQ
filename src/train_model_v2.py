
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "transferiq_dataset_v2.csv"
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# ============================================================
# 2. FEATURES
# ============================================================

NUMERIC_FEATURES = [
    "age",
    "height_in_cm",

    # Recent performance
    "appearances_90d",
    "goals_90d",
    "assists_90d",
    "minutes_90d",

    # Previous 90-day performance
    "appearances_previous_90d",
    "goals_previous_90d",
    "assists_previous_90d",
    "minutes_previous_90d",

    # Longer-term performance
    "appearances_180d",
    "goals_180d",
    "assists_180d",
    "minutes_180d",
    "yellow_cards_180d",
    "red_cards_180d",
    "goals_per90_180d",
    "assists_per90_180d",

    # Historical valuation information
    "previous_market_value_eur",
    "days_since_previous_valuation",
    "market_value_6m_reference_eur",
    "market_value_12m_reference_eur",
    "valuation_count_prior",
    "market_value_change_6m_eur",
    "market_value_change_6m_pct",
    "market_value_change_12m_eur",
    "market_value_change_12m_pct",

    # Performance trends
    "appearances_change_90d",
    "goals_change_90d",
    "assists_change_90d",
    "minutes_change_90d",
]

CATEGORICAL_FEATURES = [
    "position",
    "sub_position",
    "league",
]

CLUB_FEATURE = "valuation_club_id"

TARGET = "market_value_eur"


# ============================================================
# 3. METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)
    bias = np.mean(predicted - actual)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Bias": bias,
        "Actual_Average": np.mean(actual),
        "Predicted_Average": np.mean(predicted),
    }


def print_metrics(name, metrics):

    print(f"\n{name}")
    print("-" * 60)
    print(f"MAE:              €{metrics['MAE']:,.0f}")
    print(f"RMSE:             €{metrics['RMSE']:,.0f}")
    print(f"R²:                {metrics['R2']:.4f}")
    print(f"Prediction bias:  €{metrics['Bias']:,.0f}")
    print(f"Actual average:   €{metrics['Actual_Average']:,.0f}")
    print(f"Predicted average:€{metrics['Predicted_Average']:,.0f}")


# ============================================================
# 4. MODEL CREATION
# ============================================================

def create_model(numeric_features, categorical_features):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

    model = HistGradientBoostingRegressor(
        max_iter=250,
        learning_rate=0.06,
        max_leaf_nodes=15,
        l2_regularization=2.0,
        random_state=RANDOM_STATE,
        early_stopping=False
    )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", model)
    ])


# ============================================================
# 5. LOAD DATA
# ============================================================

print("=" * 65)
print("       TRANSFERIQ V2 MODEL TRAINING")
print("=" * 65)

print("\nLoading V2 dataset...")

df = pd.read_csv(DATA_PATH)

df["valuation_date"] = pd.to_datetime(
    df["valuation_date"],
    errors="coerce"
)

df = df.dropna(subset=["valuation_date", TARGET]).copy()

# Performance trend features
df["appearances_change_90d"] = (
    df["appearances_90d"] - df["appearances_previous_90d"]
)

df["goals_change_90d"] = (
    df["goals_90d"] - df["goals_previous_90d"]
)

df["assists_change_90d"] = (
    df["assists_90d"] - df["assists_previous_90d"]
)

df["minutes_change_90d"] = (
    df["minutes_90d"] - df["minutes_previous_90d"]
)

# Replace infinite values with missing values.
df = df.replace([np.inf, -np.inf], np.nan)

print(f"Dataset rows: {len(df):,}")
print(f"Unique players: {df['player_id'].nunique():,}")


# ============================================================
# 6. CHRONOLOGICAL SPLIT
# ============================================================

print("\nCreating chronological data splits...")

unique_dates = np.array(
    sorted(df["valuation_date"].unique())
)

development_end = int(len(unique_dates) * 0.80)
fit_end = int(development_end * 0.80)

fit_dates = unique_dates[:fit_end]

validation_dates = unique_dates[
    fit_end:development_end
]

test_dates = unique_dates[development_end:]

fit_df = df[df["valuation_date"].isin(fit_dates)].copy()

validation_df = df[
    df["valuation_date"].isin(validation_dates)
].copy()

development_df = df[
    df["valuation_date"].isin(unique_dates[:development_end])
].copy()

test_df = df[
    df["valuation_date"].isin(test_dates)
].copy()

print(f"Fit rows:        {len(fit_df):,}")
print(f"Validation rows: {len(validation_df):,}")
print(f"Development rows:{len(development_df):,}")
print(f"Test rows:       {len(test_df):,}")

print(
    "\nFit period:        ",
    fit_df["valuation_date"].min().date(),
    "to",
    fit_df["valuation_date"].max().date()
)

print(
    "Validation period: ",
    validation_df["valuation_date"].min().date(),
    "to",
    validation_df["valuation_date"].max().date()
)

print(
    "Test period:       ",
    test_df["valuation_date"].min().date(),
    "to",
    test_df["valuation_date"].max().date()
)


# ============================================================
# 7. TRAIN MODEL A AND MODEL B
# ============================================================

experiments = {
    "A": {
        "name": "Model A - No Club Identity",
        "categorical": CATEGORICAL_FEATURES,
        "model_file": "transferiq_v2_model_a.joblib",
        "metadata_file": "transferiq_v2_model_a_metadata.json",
        "prediction_file": "transferiq_v2_model_a_test_predictions.csv",
    },

    "B": {
        "name": "Model B - With Historical Club",
        "categorical": CATEGORICAL_FEATURES + [CLUB_FEATURE],
        "model_file": "transferiq_v2_model_b.joblib",
        "metadata_file": "transferiq_v2_model_b_metadata.json",
        "prediction_file": "transferiq_v2_model_b_test_predictions.csv",
    }
}

comparison_results = []

for key, config in experiments.items():

    print("\n" + "=" * 65)
    print(config["name"])
    print("=" * 65)

    categorical_features = config["categorical"]

    all_features = NUMERIC_FEATURES + categorical_features

    X_fit = fit_df[all_features]
    y_fit = np.log1p(fit_df[TARGET].astype(float))

    X_validation = validation_df[all_features]
    y_validation = validation_df[TARGET].to_numpy(dtype=float)

    X_development = development_df[all_features]
    y_development = np.log1p(
        development_df[TARGET].astype(float)
    )

    X_test = test_df[all_features]
    y_test = test_df[TARGET].to_numpy(dtype=float)

    print("\nTraining on fit period...")

    model = create_model(
        NUMERIC_FEATURES,
        categorical_features
    )

    model.fit(X_fit, y_fit)

    # --------------------------------------------------------
    # Validation calibration
    # --------------------------------------------------------

    print("Calculating validation predictions...")

    validation_log_predictions = model.predict(X_validation)

    validation_log_actual = np.log1p(y_validation)

    validation_residuals = (
    validation_log_actual - validation_log_predictions
)

    # Actual values are converted back to log space.
    validation_log_actual = np.log1p(y_validation)

    validation_residuals = (
        validation_log_actual - validation_log_predictions
    )

    smearing_factor = float(
        np.mean(np.exp(validation_residuals))
    )

    print(f"Smearing factor: {smearing_factor:.6f}")

    # --------------------------------------------------------
    # Refit on all development data
    # --------------------------------------------------------

    print("\nRefitting on all development data...")

    final_model = create_model(
        NUMERIC_FEATURES,
        categorical_features
    )

    final_model.fit(X_development, y_development)

    # --------------------------------------------------------
    # Final test predictions
    # --------------------------------------------------------

    print("Evaluating on untouched test period...")

    predicted_log = final_model.predict(X_test)

    raw_predictions = np.maximum(
        0,
        np.expm1(predicted_log)
    )

    calibrated_predictions = np.maximum(
        0,
        np.exp(predicted_log) * smearing_factor - 1
    )

    raw_metrics = calculate_metrics(
        y_test,
        raw_predictions
    )

    calibrated_metrics = calculate_metrics(
        y_test,
        calibrated_predictions
    )

    print_metrics("TEST - WITHOUT CALIBRATION", raw_metrics)
    print_metrics("TEST - WITH SMEARING CALIBRATION", calibrated_metrics)

    # --------------------------------------------------------
    # Save model and metadata
    # --------------------------------------------------------

    model_path = MODEL_DIR / config["model_file"]

    joblib.dump(final_model, model_path)

    metadata = {
        "model_name": config["name"],
        "smearing_factor": smearing_factor,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": categorical_features,
        "target": TARGET,
        "target_transform": "log1p",
        "calibration": "Duan smearing",
        "fit_start": str(fit_df["valuation_date"].min().date()),
        "fit_end": str(fit_df["valuation_date"].max().date()),
        "validation_start": str(validation_df["valuation_date"].min().date()),
        "validation_end": str(validation_df["valuation_date"].max().date()),
        "test_start": str(test_df["valuation_date"].min().date()),
        "test_end": str(test_df["valuation_date"].max().date()),
        "test_rows": int(len(test_df)),
        "raw_test_metrics": raw_metrics,
        "calibrated_test_metrics": calibrated_metrics,
    }

    metadata_path = MODEL_DIR / config["metadata_file"]

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    predictions = test_df[
        [
            "player_id",
            "player_name",
            "valuation_date",
            "competition_id",
            "league",
            TARGET
        ]
    ].copy()

    predictions["predicted_value_raw_eur"] = raw_predictions
    predictions["predicted_value_calibrated_eur"] = calibrated_predictions

    predictions.to_csv(
        MODEL_DIR / config["prediction_file"],
        index=False
    )

    comparison_results.append({
        "Model": config["name"],
        "Test_Rows": len(test_df),
        "Raw_MAE": raw_metrics["MAE"],
        "Calibrated_MAE": calibrated_metrics["MAE"],
        "Raw_RMSE": raw_metrics["RMSE"],
        "Calibrated_RMSE": calibrated_metrics["RMSE"],
        "Raw_R2": raw_metrics["R2"],
        "Calibrated_R2": calibrated_metrics["R2"],
        "Calibrated_Bias": calibrated_metrics["Bias"],
    })

    print(f"\nSaved model: {model_path}")


# ============================================================
# 8. COMPARE MODELS
# ============================================================

comparison = pd.DataFrame(comparison_results)

comparison_path = MODEL_DIR / "transferiq_v2_model_comparison.csv"

comparison.to_csv(comparison_path, index=False)

print("\n" + "=" * 65)
print("       V2 MODEL COMPARISON")
print("=" * 65)

print(
    comparison.to_string(
        index=False,
        formatters={
            "Raw_MAE": "€{:,.0f}".format,
            "Calibrated_MAE": "€{:,.0f}".format,
            "Raw_RMSE": "€{:,.0f}".format,
            "Calibrated_RMSE": "€{:,.0f}".format,
            "Raw_R2": "{:.4f}".format,
            "Calibrated_R2": "{:.4f}".format,
            "Calibrated_Bias": "€{:,.0f}".format,
        }
    )
)

print("\nSaved comparison:", comparison_path)

print("\n" + "=" * 65)
print("       V2 TRAINING COMPLETED")
print("=" * 65)
