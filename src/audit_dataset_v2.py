
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "transferiq_dataset_v2.csv"

print("=" * 65)
print("       TRANSFERIQ V2 DATASET QUALITY AUDIT")
print("=" * 65)

df = pd.read_csv(DATA_PATH)

print("\n1. DATASET OVERVIEW")
print("-" * 65)
print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")
print(f"Unique players: {df['player_id'].nunique():,}")
print(f"Date range: {df['valuation_date'].min()} to {df['valuation_date'].max()}")

print("\n2. DUPLICATE CHECK")
print("-" * 65)

duplicates = df.duplicated(
    subset=["player_id", "valuation_date", "competition_id"]
).sum()

print(f"Duplicate player/date/competition rows: {duplicates:,}")

print("\n3. TARGET VARIABLE")
print("-" * 65)

print(df["market_value_eur"].describe().round(2))
print(f"Missing target values: {df['market_value_eur'].isna().sum():,}")
print(f"Zero or negative targets: {(df['market_value_eur'] <= 0).sum():,}")

print("\n4. NEW HISTORICAL FEATURES")
print("-" * 65)

new_features = [
    "previous_market_value_eur",
    "days_since_previous_valuation",
    "market_value_6m_reference_eur",
    "market_value_12m_reference_eur",
    "valuation_count_prior",
    "market_value_change_6m_eur",
    "market_value_change_6m_pct",
    "market_value_change_12m_eur",
    "market_value_change_12m_pct",
    "appearances_90d",
    "appearances_previous_90d",
    "goals_90d",
    "goals_previous_90d",
    "assists_90d",
    "assists_previous_90d",
    "minutes_90d",
    "minutes_previous_90d",
]

for col in new_features:
    if col in df.columns:
        missing = df[col].isna().sum()
        missing_pct = missing / len(df) * 100
        print(
            f"{col:38} "
            f"Missing: {missing:>8,} "
            f"({missing_pct:5.1f}%)"
        )

print("\n5. FEATURE VALUE CHECKS")
print("-" * 65)

checks = [
    "days_since_previous_valuation",
    "valuation_count_prior",
    "market_value_change_6m_pct",
    "market_value_change_12m_pct",
    "appearances_90d",
    "appearances_previous_90d",
    "minutes_90d",
    "minutes_previous_90d",
]

for col in checks:
    if col in df.columns:
        print(f"\n{col}")
        print(df[col].describe(percentiles=[0.01, 0.50, 0.99]).round(2))

print("\n6. CLUB INFORMATION")
print("-" * 65)
print(f"Missing historical club IDs: {df['valuation_club_id'].isna().sum():,}")
print(f"Unique historical club IDs: {df['valuation_club_id'].nunique():,}")

print("\n7. LEAGUE DISTRIBUTION")
print("-" * 65)
print(df["league"].value_counts())

print("\n8. FINAL CHECK")
print("-" * 65)

numeric = df.select_dtypes(include=np.number)
infinite_values = np.isinf(numeric).sum().sum()

print(f"Infinite numeric values: {infinite_values:,}")
print(f"Completely empty columns: {df.columns[df.isna().all()].tolist()}")

print("\n" + "=" * 65)
print("       V2 AUDIT COMPLETED")
print("=" * 65)
