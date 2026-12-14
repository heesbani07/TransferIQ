
import csv
import gzip
import sqlite3
from pathlib import Path
from datetime import date
from collections import Counter

# ==========================================
# TRANSFERIQ - DATASET ENGINE
# ==========================================

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

DATABASE = PROCESSED / "transferiq_staging.sqlite"
OUTPUT = PROCESSED / "transferiq_dataset.csv"

LEAGUES = {
    "GB1": "Premier League",
    "ES1": "La Liga",
    "L1": "Bundesliga",
    "IT1": "Serie A",
    "FR1": "Ligue 1",
}

BATCH_SIZE = 10_000
MIN_MINUTES_FOR_PER90 = 450


def load_csv(connection, filename, table, columns):
    """Load selected columns from a compressed CSV into SQLite."""

    path = RAW / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")

    connection.execute(f"DROP TABLE IF EXISTS {table}")

    column_sql = ", ".join(f'"{col}" TEXT' for col in columns)

    connection.execute(
        f"CREATE TABLE {table} ({column_sql})"
    )

    placeholders = ", ".join("?" for _ in columns)

    insert_sql = (
        f"INSERT INTO {table} VALUES ({placeholders})"
    )

    total = 0
    batch = []

    print(f"\nLoading {filename}...")

    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as file:

        reader = csv.DictReader(file)

        missing_columns = set(columns) - set(reader.fieldnames or [])

        if missing_columns:
            raise ValueError(
                f"{filename} is missing columns: {missing_columns}"
            )

        for row in reader:

            batch.append(tuple(row.get(col, "") for col in columns))

            if len(batch) >= BATCH_SIZE:
                connection.executemany(insert_sql, batch)
                total += len(batch)
                batch.clear()

    if batch:
        connection.executemany(insert_sql, batch)
        total += len(batch)

    connection.commit()

    print(f"Loaded {total:,} records into {table}.")

    return total


def create_indexes(connection):
    """Create indexes for faster historical lookups."""

    print("\nCreating database indexes...")

    indexes = [
        "CREATE INDEX idx_players_id ON players(player_id)",
        "CREATE INDEX idx_appearances_player_date ON appearances(player_id, date)",
        "CREATE INDEX idx_valuations_player_date ON valuations(player_id, date)",
        "CREATE INDEX idx_valuations_competition ON valuations(competition_id)",
    ]

    for statement in indexes:
        connection.execute(statement)

    connection.commit()

    print("Indexes created successfully.")


def build_query():
    """Build one row per eligible historical valuation."""

    league_ids = ", ".join(
        f"'{league_id}'" for league_id in LEAGUES
    )

    return f"""
        SELECT
            v.player_id,
            v.date AS valuation_date,
            v.market_value_in_eur,
            v.competition_id,

            p.name AS player_name,
            p.date_of_birth,
            p.position,
            p.sub_position,
            p.height_in_cm,

            COUNT(a.appearance_id) AS appearances_180d,

            SUM(
                CASE WHEN a.date >= date(v.date, '-90 days')
                THEN 1 ELSE 0 END
            ) AS appearances_90d,

            SUM(
                CASE WHEN a.date >= date(v.date, '-90 days')
                THEN CAST(a.goals AS INTEGER) ELSE 0 END
            ) AS goals_90d,

            SUM(
                CASE WHEN a.date >= date(v.date, '-90 days')
                THEN CAST(a.assists AS INTEGER) ELSE 0 END
            ) AS assists_90d,

            SUM(
                CASE WHEN a.date >= date(v.date, '-90 days')
                THEN CAST(a.minutes_played AS INTEGER) ELSE 0 END
            ) AS minutes_90d,

            COALESCE(SUM(CAST(a.goals AS INTEGER)), 0) AS goals_180d,

            COALESCE(SUM(CAST(a.assists AS INTEGER)), 0) AS assists_180d,

            COALESCE(SUM(CAST(a.minutes_played AS INTEGER)), 0) AS minutes_180d,
            
            COALESCE(SUM(CAST(a.yellow_cards AS INTEGER)), 0) AS yellow_cards_180d,

            COALESCE(SUM(CAST(a.red_cards AS INTEGER)), 0) AS red_cards_180d

        FROM valuations v

        INNER JOIN players p
            ON p.player_id = v.player_id

        LEFT JOIN appearances a
            ON a.player_id = v.player_id
            AND a.date >= date(v.date, '-180 days')
            AND a.date < v.date
            AND a.competition_id IN ({league_ids})

        WHERE
            v.competition_id IN ({league_ids})
            AND CAST(v.market_value_in_eur AS REAL) > 0
            AND v.date >= '2013-01-01'
        GROUP BY
            v.row_id

        ORDER BY
            v.date, v.player_id
    """


def calculate_age(date_of_birth, valuation_date):

    try:
        birth = date.fromisoformat(date_of_birth[:10])
        valuation = date.fromisoformat(valuation_date[:10])

        age = valuation.year - birth.year

        if (valuation.month, valuation.day) < (
            birth.month, birth.day
        ):
            age -= 1

        if age < 0 or age > 100:
            return ""

        return age

    except (ValueError, TypeError):
        return ""


def main():

    PROCESSED.mkdir(parents=True, exist_ok=True)

    if DATABASE.exists():
        DATABASE.unlink()

    print("=" * 65)
    print("             TRANSFERIQ DATASET ENGINE")
    print("=" * 65)

    connection = sqlite3.connect(DATABASE)

    try:

        load_csv(
            connection,
            "players.csv.gz",
            "players",
            [
                "player_id",
                "name",
                "date_of_birth",
                "position",
                "sub_position",
                "height_in_cm",
            ],
        )

        load_csv(
            connection,
            "appearances.csv.gz",
            "appearances",
            [
                "appearance_id",
                "player_id",
                "date",
                "competition_id",
                "goals",
                "assists",
                "minutes_played",
                "yellow_cards",
                "red_cards",
            ],
        )

        load_csv(
            connection,
            "player_valuations.csv.gz",
            "valuations",
            [
                "player_id",
                "date",
                "market_value_in_eur",
                "player_club_domestic_competition_id",
            ],
        )

        # Rename the valuation competition column for consistency.
        connection.execute(
            "ALTER TABLE valuations RENAME COLUMN "
            "player_club_domestic_competition_id TO competition_id"
        )

        # Each valuation needs a unique row identifier.
        connection.execute(
            "ALTER TABLE valuations ADD COLUMN row_id INTEGER"
        )

        connection.execute(
            """
            UPDATE valuations
            SET row_id = rowid
            """
        )

        create_indexes(connection)

        print("\nBuilding historical player features...")
        print("This may take several minutes.")

        query = build_query()

        cursor = connection.execute(query)

        headers = [
            "player_id",
            "valuation_date",
            "market_value_eur",
            "competition_id",
            "player_name",
            "date_of_birth",
            "position",
            "sub_position",
            "height_in_cm",
            "appearances_180d",
            "appearances_90d",
            "goals_90d",
            "assists_90d",
            "minutes_90d",
            "goals_180d",
            "assists_180d",
            "minutes_180d",
            "yellow_cards_180d",
            "red_cards_180d",
            "age",
            "league",
            "goals_per90_180d",
            "assists_per90_180d",
        ]

        total = 0
        league_counts = Counter()
        missing_age = 0

        with open(
            OUTPUT, "w", newline="", encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(file, fieldnames=headers)
            writer.writeheader()

            while True:

                batch = cursor.fetchmany(BATCH_SIZE)

                if not batch:
                    break

                output_rows = []

                for row in batch:

                    values = dict(zip(headers[:19], row))

                    age = calculate_age(
                        values["date_of_birth"] or "",
                        values["valuation_date"] or "",
                    )

                    if age == "":
                        missing_age += 1

                    minutes = int(values["minutes_180d"] or 0)

                    goals = int(values["goals_180d"] or 0)
                    assists = int(values["assists_180d"] or 0)

                    if minutes >= MIN_MINUTES_FOR_PER90:

                      goals_per90 = round(goals * 90 / minutes, 3)

                      assists_per90 = round(assists * 90 / minutes, 3)
 
                    else:

                      goals_per90 = ""

                      assists_per90 = ""

                    competition = values["competition_id"]

                    output_rows.append({
                        **values,
                        "age": age,
                        "league": LEAGUES.get(competition, ""),
                        "goals_per90_180d": goals_per90,
                        "assists_per90_180d": assists_per90,
                    })

                    league_counts[competition] += 1

                writer.writerows(output_rows)
                total += len(output_rows)

                print(f"Processed {total:,} valuation snapshots...")

        print("\n" + "=" * 65)
        print("             DATASET BUILD COMPLETED")
        print("=" * 65)

        print(f"\nTotal training rows: {total:,}")
        print(f"Missing ages: {missing_age:,}")

        print("\nRows by league:")

        for league_id, league_name in LEAGUES.items():
            print(
                f"{league_name}: "
                f"{league_counts[league_id]:,}"
            )

        print(f"\nOutput file: {OUTPUT}")

        print("\nIMPORTANT:")
        print("Statistics only use appearances before the valuation date.")
        print("Only appearances in the five selected leagues are counted.")

    except Exception as error:

        print("\nDATASET BUILD FAILED:")
        print(error)
        raise

    finally:
        connection.close()


if __name__ == "__main__":
    main()
