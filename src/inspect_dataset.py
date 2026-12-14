
import urllib.request
import gzip
import csv
import io

# ==========================================
# TRANSFERIQ
# Football Dataset Explorer
# ==========================================

BASE_URL = (
    "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/"
)

TABLES = [
    "players",
    "appearances",
    "player_valuations",
    "games",
    "competitions",
]


def inspect_table(table):

    url = f"{BASE_URL}{table}.csv.gz"

    print("\n" + "=" * 60)
    print(f"INSPECTING: {table.upper()}")
    print("=" * 60)

    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "TransferIQ/1.0"}
        )

        with urllib.request.urlopen(request, timeout=60) as response:

            with gzip.GzipFile(fileobj=response) as compressed:

                text_stream = io.TextIOWrapper(
                    compressed,
                    encoding="utf-8"
                )

                reader = csv.reader(text_stream)

                # Read column names
                headers = next(reader)

                print("\nAVAILABLE COLUMNS:")

                for column in headers:
                    print(f" - {column}")

                print("\nFIRST 5 RECORDS:")

                for index, row in enumerate(reader):

                    if index == 5:
                        break

                    print(dict(zip(headers, row)))

        print("\nSuccessfully inspected:", table)

    except Exception as error:

        print("\nERROR:", error)


def main():

    print("\n" + "=" * 60)
    print("          TRANSFERIQ DATA EXPLORER")
    print("=" * 60)

    for table in TABLES:
        inspect_table(table)

    print("\n" + "=" * 60)
    print("          INSPECTION FINISHED")
    print("=" * 60)


if __name__ == "__main__":
    main()