
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "data" / "processed" / "transferiq_dataset.csv"


def main():
    df = pd.read_csv(FILE, low_memory=False)

    df["valuation_date"] = pd.to_datetime(df["valuation_date"])
    df["year"] = df["valuation_date"].dt.year

    print("=" * 65)
    print("       TRANSFERIQ DEEP DATA DIAGNOSTIC")
    print("=" * 65)

    # 1. Date coverage
    print("\n1. DATASET DATE RANGE")
    print("-" * 65)
    print("First valuation:", df["valuation_date"].min())
    print("Last valuation:", df["valuation_date"].max())

    # 2. Missing 180-day statistics by year
    print("\n2. MISSING 180-DAY STATISTICS BY YEAR")
    print("-" * 65)

    stats = [
        "goals_180d",
        "assists_180d",
        "minutes_180d",
        "yellow_cards_180d",
        "red_cards_180d"
    ]

    yearly = df.groupby("year").agg(
        total_rows=("player_id", "size"),
        missing_180d=("minutes_180d", lambda x: x.isna().sum()),
        average_appearances=("appearances_180d", "mean")
    )

    yearly["missing_percentage"] = (
        yearly["missing_180d"] / yearly["total_rows"] * 100
    )

    print(yearly.to_string())

    # 3. Missing stats despite recorded appearances
    print("\n3. MISSING 180-DAY STATS BUT APPEARANCES EXIST")
    print("-" * 65)

    inconsistent = df[
        df["minutes_180d"].isna()
        & (df["appearances_180d"] > 0)
    ]

    print("Rows with missing minutes but appearances > 0:",
          len(inconsistent))

    if not inconsistent.empty:
        print(inconsistent[
            ["player_name", "valuation_date",
             "appearances_180d", "minutes_180d"]
        ].head(10).to_string(index=False))

    # 4. Per-90 outliers
    print("\n4. EXTREME PER-90 VALUES")
    print("-" * 65)

    for column in ["goals_per90_180d", "assists_per90_180d"]:
        print(f"\nHighest values for {column}:")

        print(
            df.nlargest(10, column)[
                ["player_name", "valuation_date",
                 "minutes_180d", "goals_180d", column]
            ].to_string(index=False)
        )

    # 5. Check zero appearances vs missing stats
    print("\n5. APPEARANCE AND STATISTICS CONSISTENCY")
    print("-" * 65)

    print("Rows with zero 180-day appearances:",
          (df["appearances_180d"] == 0).sum())

    print("Rows with zero appearances but non-missing minutes:",
          (
              (df["appearances_180d"] == 0)
              & df["minutes_180d"].notna()
          ).sum())

    print("Rows with appearances but missing minutes:",
          (
              (df["appearances_180d"] > 0)
              & df["minutes_180d"].isna()
          ).sum())

    # 6. Market value distribution
    print("\n6. MARKET VALUE DISTRIBUTION")
    print("-" * 65)

    print(
        df["market_value_eur"].describe(
            percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
        ).to_string()
    )

    print("\n" + "=" * 65)
    print("             DIAGNOSTIC COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
