
import urllib.request
import gzip
import csv
import io

# ==========================================
# TRANSFERIQ - VERIFIED LEAGUE IDENTIFICATION
# ==========================================

BASE_URL = (
    "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/"
)

TARGET_LEAGUES = {
    "Premier League": {
        "id": "GB1",
        "country": "England"
    },
    "La Liga": {
        "id": "ES1",
        "country": "Spain"
    },
    "Bundesliga": {
        "id": "L1",
        "country": "Germany"
    },
    "Serie A": {
        "id": "IT1",
        "country": "Italy"
    },
    "Ligue 1": {
        "id": "FR1",
        "country": "France"
    }
}


def identify_leagues():

    url = f"{BASE_URL}competitions.csv.gz"

    print("\n" + "=" * 65)
    print("       TRANSFERIQ - VERIFIED LEAGUE IDENTIFICATION")
    print("=" * 65)

    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "TransferIQ/1.0"}
        )

        with urllib.request.urlopen(request, timeout=60) as response:

            with gzip.GzipFile(fileobj=response) as compressed:

                stream = io.TextIOWrapper(
                    compressed,
                    encoding="utf-8"
                )

                reader = csv.DictReader(stream)
                competitions = list(reader)

        print(f"\nTotal competitions: {len(competitions)}")

        print("\nVERIFYING FIVE TARGET LEAGUES")
        print("-" * 65)

        verified = 0

        for league, details in TARGET_LEAGUES.items():

            expected_id = details["id"]
            expected_country = details["country"]

            matches = [
                row for row in competitions
                if row.get("competition_id") == expected_id
            ]

            print(f"\n{league.upper()}")

            if not matches:
                print(f"NOT FOUND: {expected_id}")
                continue

            match = matches[0]

            actual_country = match.get("country_name", "")
            competition_type = match.get("type", "")
            subtype = match.get("sub_type", "")

            if (
                actual_country == expected_country
                and competition_type == "domestic_league"
                and subtype == "first_tier"
            ):

                print("STATUS: VERIFIED")
                print("Competition ID:", expected_id)
                print("Country:", actual_country)
                print("Competition name:", match.get("name"))
                print("Type:", competition_type)
                print("Subtype:", subtype)

                verified += 1

            else:

                print("STATUS: VERIFICATION FAILED")
                print("Expected country:", expected_country)
                print("Actual country:", actual_country)
                print("Competition type:", competition_type)
                print("Subtype:", subtype)

        print("\n" + "=" * 65)
        print(f"VERIFIED LEAGUES: {verified}/5")
        print("=" * 65)

        if verified == 5:
            print("ALL FIVE LEAGUES SUCCESSFULLY VERIFIED!")
        else:
            print("Some leagues need further investigation.")

    except Exception as error:

        print("\nERROR:", error)


if __name__ == "__main__":
    identify_leagues()
