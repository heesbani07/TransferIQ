
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "processed" / "transferiq_dataset.csv"


def main():

    print("=" * 65)
    print("       TRANSFERIQ TRAINING DATASET AUDIT")
    print("=" * 65)

    if not DATASET.exists():
        print("ERROR: Dataset not found!")
        return

    # Load the dataset
    df = pd.read_csv(DATASET, low_memory=False)

    print("\nDATASET SHAPE")
    print("-" * 65)
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    print("\nAVAILABLE FEATURES")
    print("-" * 65)

    for column in df.columns:
        print(f"{column}: {df[column].dtype}")

    print("\nMISSING VALUES")
    print("-" * 65)

    missing = df.isnull().sum()

    for column, count in missing.items():
        if count > 0:
            percentage = count / len(df) * 100
            print(f"{column}: {count:,} ({percentage:.2f}%)")

    print("\nDUPLICATE RECORDS")
    print("-" * 65)
    print(f"Exact duplicate rows: {df.duplicated().sum():,}")

    print("\nNUMERICAL SUMMARY")
    print("-" * 65)
    print(df.describe().to_string())

    print("\nSAMPLE RECORDS")
    print("-" * 65)
    print(df.head(5).to_string(index=False))

    print("\nMARKET VALUE DISTRIBUTION")
    print("-" * 65)

    if "market_value_eur" in df.columns:

        print(
            df["market_value_eur"].describe(
                percentiles=[
                    0.25, 0.50, 0.75,
                    0.90, 0.95, 0.99
                ]
            ).to_string()
        )

    else:
        print("ERROR: market_value_eur column not found!")

    print("\n" + "=" * 65)
    print("              AUDIT COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
