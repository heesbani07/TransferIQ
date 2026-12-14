
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.dummy import DummyRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# TRANSFERIQ - CALIBRATED MODEL TRAINING
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATASET = ROOT / "data" / "processed" / "transferiq_dataset.csv"
MODEL_DIR = ROOT / "models"

RANDOM_STATE = 42


def evaluate(actual, predicted):
    """Calculate evaluation metrics in euros."""

    return {
        "MAE_EUR": mean_absolute_error(actual, predicted),
        "RMSE_EUR": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }


def main():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("       TRANSFERIQ CALIBRATED MODEL TRAINING")
    print("=" * 65)

    # 1. Load dataset
    print("\nLoading dataset...")

    df = pd.read_csv(DATASET, low_memory=False)

    df["valuation_date"] = pd.to_datetime(df["valuation_date"])
    df = df[df["market_value_eur"] > 0].copy()

    # Sort chronologically
    df = df.sort_values(
        ["valuation_date", "player_id"]
    ).reset_index(drop=True)

    print(f"Loaded {len(df):,} records.")

    # 2. Features
    numeric_features = [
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

    categorical_features = [
        "position",
        "sub_position",
        "league",
    ]

    feature_columns = numeric_features + categorical_features

    X = df[feature_columns]
    y = np.log1p(df["market_value_eur"])
    actual_values = df["market_value_eur"]

    # 3. Chronological train / validation / test split
    print("\nPreparing chronological splits...")

    unique_dates = np.sort(df["valuation_date"].unique())

    test_index = int(len(unique_dates) * 0.80)
    test_start = unique_dates[test_index]

    development_dates = unique_dates[:test_index]

    validation_index = int(len(development_dates) * 0.80)
    validation_start = development_dates[validation_index]

    fit_mask = df["valuation_date"] < validation_start

    validation_mask = (
        (df["valuation_date"] >= validation_start)
        & (df["valuation_date"] < test_start)
    )

    development_mask = df["valuation_date"] < test_start
    test_mask = df["valuation_date"] >= test_start

    X_fit = X.loc[fit_mask]
    y_fit = y.loc[fit_mask]

    X_validation = X.loc[validation_mask]
    y_validation = y.loc[validation_mask]
    actual_validation = actual_values.loc[validation_mask]

    X_development = X.loc[development_mask]
    y_development = y.loc[development_mask]

    X_test = X.loc[test_mask]
    actual_test = actual_values.loc[test_mask]

    print(f"Model fitting records: {len(X_fit):,}")
    print(f"Validation records:    {len(X_validation):,}")
    print(f"Final training records: {len(X_development):,}")
    print(f"Test records:           {len(X_test):,}")

    print(f"Validation begins: {validation_start}")
    print(f"Test begins:       {test_start}")

    # 4. Preprocessing
    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median", add_indicator=True)
        ),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

    # 5. Candidate models
    models = {
        "Dummy Baseline": DummyRegressor(strategy="median"),

        "Ridge Regression": Ridge(alpha=10.0),

        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            min_samples_leaf=3,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        ),
    }

    # 6. Select the best model using validation data
    print("\n" + "=" * 65)
    print("MODEL SELECTION ON VALIDATION DATA")
    print("=" * 65)

    validation_results = []
    validation_models = {}

    for name, estimator in models.items():

        print(f"\nTraining: {name}")

        pipeline = Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("model", clone(estimator)),
        ])

        pipeline.fit(X_fit, y_fit)

        validation_log_predictions = pipeline.predict(X_validation)

        validation_predictions = np.maximum(
            0,
            np.expm1(validation_log_predictions)
        )

        mae = mean_absolute_error(
            actual_validation,
            validation_predictions
        )

        validation_results.append({
            "model": name,
            "validation_MAE_EUR": mae,
        })

        validation_models[name] = pipeline

        print(f"Validation MAE: €{mae:,.0f}")

    validation_df = pd.DataFrame(validation_results)
    validation_df = validation_df.sort_values("validation_MAE_EUR")

    best_name = validation_df.iloc[0]["model"]
    best_validation_model = validation_models[best_name]

    print("\nSelected model:", best_name)

    # 7. Calculate Duan's smearing correction
    print("\nCalculating smearing correction...")

    validation_log_predictions = best_validation_model.predict(
        X_validation
    )

    log_residuals = (
        y_validation.to_numpy() - validation_log_predictions
    )

    smearing_factor = float(
        np.mean(np.exp(log_residuals))
    )

    print(f"Smearing factor: {smearing_factor:.6f}")

    # 8. Refit selected model on all development data
    print("\nRefitting selected model on all pre-test data...")

    final_model = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", clone(models[best_name])),
    ])

    final_model.fit(X_development, y_development)

    # 9. Evaluate on untouched test data
    print("\n" + "=" * 65)
    print("FINAL TEST EVALUATION")
    print("=" * 65)

    test_log_predictions = final_model.predict(X_test)

    raw_predictions = np.maximum(
        0,
        np.expm1(test_log_predictions)
    )

    calibrated_predictions = np.maximum(
        0,
        np.exp(test_log_predictions) * smearing_factor - 1
    )

    raw_metrics = evaluate(
        actual_test,
        raw_predictions
    )

    calibrated_metrics = evaluate(
        actual_test,
        calibrated_predictions
    )

    print("\nWITHOUT CALIBRATION")

    print(f"MAE:  €{raw_metrics['MAE_EUR']:,.0f}")
    print(f"RMSE: €{raw_metrics['RMSE_EUR']:,.0f}")
    print(f"R²:   {raw_metrics['R2']:.4f}")

    print("\nWITH SMEARING CORRECTION")

    print(f"MAE:  €{calibrated_metrics['MAE_EUR']:,.0f}")
    print(f"RMSE: €{calibrated_metrics['RMSE_EUR']:,.0f}")
    print(f"R²:   {calibrated_metrics['R2']:.4f}")

    # 10. Save calibrated model and metadata
    model_path = MODEL_DIR / "transferiq_calibrated_model.joblib"

    joblib.dump(final_model, model_path)

    metadata = {
        "model_name": best_name,
        "target": "market_value_eur",
        "target_transformation": "log1p",
        "calibration": "Duan smearing correction",
        "smearing_factor": smearing_factor,
        "validation_start_date": str(validation_start),
        "test_start_date": str(test_start),
        "model_fit_rows": int(len(X_fit)),
        "validation_rows": int(len(X_validation)),
        "final_training_rows": int(len(X_development)),
        "testing_rows": int(len(X_test)),
        "features": feature_columns,
        "raw_test_metrics": raw_metrics,
        "calibrated_test_metrics": calibrated_metrics,
    }

    metadata_path = MODEL_DIR / "calibrated_model_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    # Save test predictions for later analysis
    predictions_df = df.loc[test_mask, [
        "player_name",
        "valuation_date",
        "league",
        "position",
        "market_value_eur",
    ]].copy()

    predictions_df["raw_prediction_eur"] = raw_predictions
    predictions_df["calibrated_prediction_eur"] = calibrated_predictions

    predictions_path = MODEL_DIR / "calibrated_test_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)

    print("\n" + "=" * 65)
    print("CALIBRATED MODEL SAVED")
    print("=" * 65)

    print(f"Model:       {model_path}")
    print(f"Metadata:    {metadata_path}")
    print(f"Predictions: {predictions_path}")

    print("\nOriginal baseline files have not been overwritten.")

    print("\n" + "=" * 65)
    print("       TRANSFERIQ TRAINING COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
