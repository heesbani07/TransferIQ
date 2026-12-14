
import gzip
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

FILES = [
    "players.csv.gz",
    "appearances.csv.gz",
    "player_valuations.csv.gz",
]

for filename in FILES:

    path = RAW_DIR / filename

    print("\n" + "=" * 65)
    print(f"FILE: {filename}")
    print("=" * 65)

    with gzip.open(
        path,
        "rt",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.reader(file)
        headers = next(reader)

        for index, column in enumerate(headers, start=1):
            print(f"{index:02d}. {column}")
