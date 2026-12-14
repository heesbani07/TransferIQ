
import csv
import gzip
import sqlite3
from pathlib import Path
from datetime import date
from collections import Counter


# ============================================================
# TRANSFERIQ V2 - ADVANCED DATASET ENGINE
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

DATABASE = PROCESSED / "transferiq_staging_v2.sqlite"
OUTPUT = PROCESSED / "transferiq_dataset_v2.csv"

LEAGUES = {
    "GB1": "Premier League",
    "ES1": "La Liga",
    "L1": "Bundesliga",
    "IT1": "Serie A",
    "FR1": "Ligue 1",
}

BATCH_SIZE = 10_000
MIN_MINUTES_FOR_PER90 = 450


# ============================================================
# 1. LOAD COMPRESSED CSV INTO SQLITE
# ============================================================

def load_csv(connection, filename, table, columns):

    path = RAW / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")

    connection.execute(f'DROP TABLE IF EXISTS "{table}"')

    column_sql = ", ".join(
        f'"{column}" TEXT' for column in columns
    )

    connection.execute(
        f'CREATE TABLE "{table}" ({column_sql})'
    )

    placeholders = ", ".join("?" for _ in columns)

    insert_sql = (
        f'INSERT INTO "{table}" VALUES ({placeholders})'
    )

    total = 0
    batch = []

    print(f"\nLoading {filename}...")

    with gzip.open(
        path,
        "rt",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        missing_columns = (
            set(columns) - set(reader.fieldnames or [])
        )

        if missing_columns:
            raise ValueError(
                f"{filename} is missing columns: "
                f"{missing_columns}"
            )

        for row in reader:

            batch.append(
                tuple(row.get(column, "") for column in columns)
            )

            if len(batch) >= BATCH_SIZE:

                connection.executemany(
                    insert_sql,
                    batch
                )

                total += len(batch)
                batch.clear()

    if batch:

        connection.executemany(
            insert_sql,
            batch
        )

        total += len(batch)

    connection.commit()

    print(f"Loaded {total:,} records into {table}.")

    return total


# ============================================================
# 2. CREATE DATABASE INDEXES
# ============================================================

def create_indexes(connection):

    print("\nCreating database indexes...")

    indexes = [

        """
        CREATE INDEX idx_players_id_v2
        ON players(player_id)
        """,

        """
        CREATE INDEX idx_appearances_player_date_v2
        ON appearances(player_id, date)
        """,

        """
        CREATE INDEX idx_valuations_player_date_v2
        ON valuations(player_id, date, row_id)
        """,

        """
        CREATE INDEX idx_valuations_competition_v2
        ON valuations(competition_id)
        """,
    ]

    for statement in indexes:
        connection.execute(statement)

    connection.commit()

    print("Indexes created successfully.")


# ============================================================
# 3. CALCULATE PLAYER AGE
# ============================================================

def calculate_age(date_of_birth, valuation_date):

    try:

        birth = date.fromisoformat(
            date_of_birth[:10]
        )

        valuation = date.fromisoformat(
            valuation_date[:10]
        )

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


# ============================================================
# 4. SAFELY CONVERT VALUES TO NUMBERS
# ============================================================

def safe_float(value):

    try:

        if value is None or value == "":
            return None

        return float(value)

    except (ValueError, TypeError):

        return None


# ============================================================
# 5. BUILD HISTORICAL FEATURE QUERY
# ============================================================

def build_query():

    league_ids = ", ".join(
        f"'{league_id}'"
        for league_id in LEAGUES
    )

    return f"""

        SELECT

            -- Player and valuation information

            v.player_id,

            v.date AS valuation_date,

            CAST(
                v.market_value_in_eur AS REAL
            ) AS market_value_eur,

            v.competition_id,

            p.name AS player_name,

            p.date_of_birth,

            p.position,

            p.sub_position,

            p.height_in_cm,

            -- Historical club information

            v.current_club_name AS valuation_club_name,

            v.current_club_id AS valuation_club_id,


            -- Recent 180-day statistics

            COUNT(a.appearance_id)
                AS appearances_180d,


            -- Recent 90-day statistics

            SUM(
                CASE
                    WHEN a.date >= date(v.date, '-90 days')
                    THEN 1
                    ELSE 0
                END
            ) AS appearances_90d,


            SUM(
                CASE
                    WHEN a.date >= date(v.date, '-90 days')
                    THEN CAST(a.goals AS INTEGER)
                    ELSE 0
                END
            ) AS goals_90d,


            SUM(
                CASE
                    WHEN a.date >= date(v.date, '-90 days')
                    THEN CAST(a.assists AS INTEGER)
                    ELSE 0
                END
            ) AS assists_90d,


            SUM(
                CASE
                    WHEN a.date >= date(v.date, '-90 days')
                    THEN CAST(a.minutes_played AS INTEGER)
                    ELSE 0
                END
            ) AS minutes_90d,


            -- Previous 90-day statistics
            -- This period is 90 to 180 days before valuation.

            SUM(
                CASE
                    WHEN a.date < date(v.date, '-90 days')
                    THEN 1
                    ELSE 0
                END
            ) AS appearances_previous_90d,


            SUM(
                CASE
                    WHEN a.date < date(v.date, '-90 days')
                    THEN CAST(a.goals AS INTEGER)
                    ELSE 0
                END
            ) AS goals_previous_90d,


            SUM(
                CASE
                    WHEN a.date < date(v.date, '-90 days')
                    THEN CAST(a.assists AS INTEGER)
                    ELSE 0
                END
            ) AS assists_previous_90d,


            SUM(
                CASE
                    WHEN a.date < date(v.date, '-90 days')
                    THEN CAST(a.minutes_played AS INTEGER)
                    ELSE 0
                END
            ) AS minutes_previous_90d,


            -- Complete 180-day statistics

            COALESCE(
                SUM(CAST(a.goals AS INTEGER)),
                0
            ) AS goals_180d,


            COALESCE(
                SUM(CAST(a.assists AS INTEGER)),
                0
            ) AS assists_180d,


            COALESCE(
                SUM(CAST(a.minutes_played AS INTEGER)),
                0
            ) AS minutes_180d,


            COALESCE(
                SUM(CAST(a.yellow_cards AS INTEGER)),
                0
            ) AS yellow_cards_180d,


            COALESCE(
                SUM(CAST(a.red_cards AS INTEGER)),
                0
            ) AS red_cards_180d,


            -- Previous historical market valuation

            (
                SELECT CAST(pv.market_value_in_eur AS REAL)

                FROM valuations pv

                WHERE pv.player_id = v.player_id

                    AND pv.date < v.date

                    AND CAST(
                        pv.market_value_in_eur AS REAL
                    ) > 0

                ORDER BY
                    pv.date DESC,
                    pv.row_id DESC

                LIMIT 1

            ) AS previous_market_value_eur,


            -- Date of previous valuation

            (
                SELECT pv.date

                FROM valuations pv

                WHERE pv.player_id = v.player_id

                    AND pv.date < v.date

                    AND CAST(
                        pv.market_value_in_eur AS REAL
                    ) > 0

                ORDER BY
                    pv.date DESC,
                    pv.row_id DESC

                LIMIT 1

            ) AS previous_valuation_date,


            -- Days since previous valuation

            (
                SELECT
                    julianday(v.date) - julianday(pv.date)

                FROM valuations pv

                WHERE pv.player_id = v.player_id

                    AND pv.date < v.date

                    AND CAST(
                        pv.market_value_in_eur AS REAL
                    ) > 0

                ORDER BY
                    pv.date DESC,
                    pv.row_id DESC

                LIMIT 1

            ) AS days_since_previous_valuation,


            -- Six-month historical reference valuation
            -- Latest valuation between 6 and 9 months before target.

            (
                SELECT CAST(pv.market_value_in_eur AS REAL)

                FROM valuations pv

                WHERE pv.player_id = v.player_id

                    AND pv.date <= date(v.date, '-6 months')

                    AND pv.date >= date(v.date, '-9 months')

                    AND CAST(
                        pv.market_value_in_eur AS REAL
                    ) > 0

                ORDER BY
                    pv.date DESC,
                    pv.row_id DESC

                LIMIT 1

            ) AS market_value_6m_reference_eur,


            -- Twelve-month historical reference valuation
            -- Latest valuation between 12 and 15 months before target.

            (
                SELECT CAST(pv.market_value_in_eur AS REAL)

                FROM valuations pv

                WHERE pv.player_id = v.player_id

                    AND pv.date <= date(v.date, '-12 months')

                    AND pv.date >= date(v.date, '-15 months')

                    AND CAST(
                        pv.market_value_in_eur AS REAL
                    ) > 0

                ORDER BY
                    pv.date DESC,
                    pv.row_id DESC

                LIMIT 1

            ) AS market_value_12m_reference_eur,


            -- Number of historical valuations before target date

            (
                SELECT COUNT(*)

                FROM valuations pv

                WHERE pv.player_id = v.player_id

                    AND pv.date < v.date

                    AND CAST(
                        pv.market_value_in_eur AS REAL
                    ) > 0

            ) AS valuation_count_prior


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

            AND CAST(
                v.market_value_in_eur AS REAL
            ) > 0

            AND v.date >= '2013-01-01'


        GROUP BY v.row_id


        ORDER BY
            v.date,
            v.player_id

    """


# ============================================================
# 6. OUTPUT COLUMN DEFINITIONS
# ============================================================

QUERY_COLUMNS = [

    "player_id",
    "valuation_date",
    "market_value_eur",
    "competition_id",

    "player_name",
    "date_of_birth",
    "position",
    "sub_position",
    "height_in_cm",

    "valuation_club_name",
    "valuation_club_id",

    "appearances_180d",
    "appearances_90d",
    "goals_90d",
    "assists_90d",
    "minutes_90d",

    "appearances_previous_90d",
    "goals_previous_90d",
    "assists_previous_90d",
    "minutes_previous_90d",

    "goals_180d",
    "assists_180d",
    "minutes_180d",
    "yellow_cards_180d",
    "red_cards_180d",

    "previous_market_value_eur",
    "previous_valuation_date",
    "days_since_previous_valuation",

    "market_value_6m_reference_eur",
    "market_value_12m_reference_eur",

    "valuation_count_prior",
]


OUTPUT_COLUMNS = QUERY_COLUMNS + [

    "market_value_change_6m_eur",
    "market_value_change_6m_pct",

    "market_value_change_12m_eur",
    "market_value_change_12m_pct",

    "age",
    "league",

    "goals_per90_180d",
    "assists_per90_180d",

]


# ============================================================
# 7. CALCULATE NEW HISTORICAL FEATURES
# ============================================================

def create_output_row(values):

    age = calculate_age(
        values["date_of_birth"] or "",
        values["valuation_date"] or ""
    )

    previous_value = safe_float(
        values["previous_market_value_eur"]
    )

    six_month_value = safe_float(
        values["market_value_6m_reference_eur"]
    )

    twelve_month_value = safe_float(
        values["market_value_12m_reference_eur"]
    )


    # Six-month market-value change

    if previous_value is not None and six_month_value is not None:

        change_6m = previous_value - six_month_value

        if six_month_value > 0:

            change_6m_pct = (
                change_6m / six_month_value
            ) * 100

        else:

            change_6m_pct = ""

    else:

        change_6m = ""
        change_6m_pct = ""


    # Twelve-month market-value change

    if previous_value is not None and twelve_month_value is not None:

        change_12m = previous_value - twelve_month_value

        if twelve_month_value > 0:

            change_12m_pct = (
                change_12m / twelve_month_value
            ) * 100

        else:

            change_12m_pct = ""

    else:

        change_12m = ""
        change_12m_pct = ""


    # Calculate per-90 statistics

    minutes = int(
        values["minutes_180d"] or 0
    )

    goals = int(
        values["goals_180d"] or 0
    )

    assists = int(
        values["assists_180d"] or 0
    )

    if minutes >= MIN_MINUTES_FOR_PER90:

        goals_per90 = round(
            goals * 90 / minutes,
            3
        )

        assists_per90 = round(
            assists * 90 / minutes,
            3
        )

    else:

        goals_per90 = ""
        assists_per90 = ""


    competition = values["competition_id"]

    return {

        **values,

        "market_value_change_6m_eur": change_6m,

        "market_value_change_6m_pct": change_6m_pct,

        "market_value_change_12m_eur": change_12m,

        "market_value_change_12m_pct": change_12m_pct,

        "age": age,

        "league": LEAGUES.get(competition, ""),

        "goals_per90_180d": goals_per90,

        "assists_per90_180d": assists_per90,

    }


# ============================================================
# 8. MAIN DATASET BUILDING FUNCTION
# ============================================================

def main():

    PROCESSED.mkdir(
        parents=True,
        exist_ok=True
    )

    if DATABASE.exists():

        DATABASE.unlink()

    print("=" * 65)

    print("       TRANSFERIQ V2 DATASET ENGINE")

    print("=" * 65)


    connection = sqlite3.connect(DATABASE)

    try:

        # Load player profiles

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


        # Load match appearances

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


        # Load complete historical valuations

        load_csv(
            connection,
            "player_valuations.csv.gz",
            "valuations",
            [
                "player_id",
                "date",
                "market_value_in_eur",
                "current_club_name",
                "current_club_id",
                "player_club_domestic_competition_id",
            ],
        )


        # Rename competition column

        connection.execute(
            """
            ALTER TABLE valuations
            RENAME COLUMN
            player_club_domestic_competition_id
            TO competition_id
            """
        )


        # Add unique row identifier

        connection.execute(
            """
            ALTER TABLE valuations
            ADD COLUMN row_id INTEGER
            """
        )

        connection.execute(
            """
            UPDATE valuations
            SET row_id = rowid
            """
        )

        connection.commit()


        # Create indexes

        create_indexes(connection)


        # Build query

        print("\nBuilding V2 historical features...")

        print("Calculating previous valuations...")

        print("Calculating market-value changes...")

        print("Calculating performance trends...")

        print("\nThis may take several minutes.")


        query = build_query()

        cursor = connection.execute(query)


        # Prepare output tracking

        total = 0

        league_counts = Counter()

        missing_age = 0

        missing_previous_value = 0

        missing_6m_reference = 0

        missing_12m_reference = 0


        # Write output dataset

        with open(
            OUTPUT,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=OUTPUT_COLUMNS
            )

            writer.writeheader()


            while True:

                batch = cursor.fetchmany(BATCH_SIZE)

                if not batch:
                    break

                output_rows = []

                for row in batch:

                    values = dict(
                        zip(QUERY_COLUMNS, row)
                    )

                    output_row = create_output_row(
                        values
                    )

                    if output_row["age"] == "":
                        missing_age += 1

                    if output_row["previous_market_value_eur"] is None:
                        missing_previous_value += 1

                    if output_row["market_value_6m_reference_eur"] is None:
                        missing_6m_reference += 1

                    if output_row["market_value_12m_reference_eur"] is None:
                        missing_12m_reference += 1

                    output_rows.append(output_row)

                    league_counts[
                        output_row["competition_id"]
                    ] += 1


                writer.writerows(output_rows)

                total += len(output_rows)

                print(
                    f"Processed {total:,} valuation snapshots..."
                )


        # Completion report

        print("\n" + "=" * 65)

        print("       TRANSFERIQ V2 BUILD COMPLETED")

        print("=" * 65)


        print(f"\nTotal training rows: {total:,}")

        print(f"Missing ages: {missing_age:,}")

        print(
            "Missing previous valuations: "
            f"{missing_previous_value:,}"
        )

        print(
            "Missing 6-month references: "
            f"{missing_6m_reference:,}"
        )

        print(
            "Missing 12-month references: "
            f"{missing_12m_reference:,}"
        )


        print("\nRows by league:")

        for league_id, league_name in LEAGUES.items():

            print(
                f"{league_name}: "
                f"{league_counts[league_id]:,}"
            )


        print("\nNew features created:")

        for column in OUTPUT_COLUMNS:
            print(f"- {column}")


        print(f"\nDatabase: {DATABASE}")

        print(f"Dataset:  {OUTPUT}")


        print("\nIMPORTANT:")

        print(
            "Historical valuation features use records "
            "strictly before the target valuation date."
        )

        print(
            "Performance statistics use appearances "
            "strictly before the target valuation date."
        )

        print(
            "Historical reference valuations have a "
            "maximum 90-day tolerance."
        )

        print(
            "Only target valuations and appearances "
            "from the five selected leagues are included."
        )


    except Exception as error:

        print("\nV2 DATASET BUILD FAILED:")

        print(error)

        raise


    finally:

        connection.close()


# ============================================================
# 9. EXECUTION
# ============================================================

if __name__ == "__main__":

    main()
