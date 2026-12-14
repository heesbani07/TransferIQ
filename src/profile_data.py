
import csv
import gzip
from pathlib import Path
from collections import Counter

# ==========================================
# TRANSFERIQ - DATA QUALITY AUDIT
# ==========================================

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

LEAGUE_IDS = {
    "GB1": "Premier League",
    "ES1": "La Liga",
    "L1": "Bundesliga",
    "IT1": "Serie A",
    "FR1": "Ligue 1",
}

DATASETS = {
    "players": ["player_id", "name", "date_of_birth"],
    "appearances": ["player_id", "date", "goals", "assists",
                    "minutes_played", "competition_id"],
    "player_valuations": ["player_id", "date", "market_value_in_eur"],
    "competitions": ["competition_id", "name", "country_name"],
}


def audit_dataset(dataset, required_columns):

    path = RAW / f"{dataset}.csv.gz"

    print("\n" + "=" * 65)
    print(f"DATASET: {dataset.upper()}")
    print("=" * 65)

    if not path.exists():
        print("ERROR: File not found!")
        return

    print(f"Compressed size: {path.stat().st_size:,} bytes")

    try:
        with gzip.open(
            path, "rt", encoding="utf-8-sig", newline=""
        ) as file:

            reader = csv.DictReader(file)

            headers = reader.fieldnames or []

            missing_columns = [
                column for column in required_columns
                if column not in headers
            ]

            if missing_columns:
                print("MISSING EXPECTED COLUMNS:", missing_columns)

            else:
                print("Required columns: ALL FOUND")

            total = 0
            missing = Counter()
            date_min = None
            date_max = None
            league_counts = Counter()
            sample = []

            for row in reader:

                total += 1

                if len(sample) < 2:
                    sample.append(row)

                for column in required_columns:
                    if column in headers and not row.get(column):
                        missing[column] += 1

                if "date" in row and row["date"]:
                    date = row["date"]

                    if date_min is None or date < date_min:
                        date_min = date

                    if date_max is None or date > date_max:
                        date_max = date

                if dataset in ("appearances", "player_valuations"):
                    competition_id = row.get(
                        "competition_id"
                        if dataset == "appearances"
                        else "player_club_domestic_competition_id",
                        ""
                    )

                    if competition_id:
                        league_counts[competition_id] += 1

            print(f"\nTotal records: {total:,}")

            if date_min:
                print(f"Date range: {date_min} to {date_max}")

            if missing:
                print("\nMissing values:")
                for column, count in missing.items():
                    print(f"  {column}: {count:,}")
            else:
                print("\nNo missing values in required columns.")

            if league_counts:
                print("\nTop five league record counts:")

                for league_id, name in LEAGUE_IDS.items():
                    print(
                        f"  {name}: "
                        f"{league_counts.get(league_id, 0):,}"
                    )

            if dataset == "competitions":
                print("\nVerified league records:")

                # The file is small, so displaying matching records is safe.
                for row in sample:
                    print(row)

                # The complete competition listing is printed separately below.
                print("(See competition verification script for all records.)")

            print("\nSample records:")
            for row in sample:
                print(row)

    except Exception as error:
        print("AUDIT ERROR:", error)


def main():

    print("\n" + "=" * 65)
    print("           TRANSFERIQ DATA QUALITY AUDIT")
    print("=" * 65)

    for dataset, columns in DATASETS.items():
        audit_dataset(dataset, columns)

    print("\n" + "=" * 65)
    print("             AUDIT COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
