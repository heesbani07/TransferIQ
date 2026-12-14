
import urllib.request
import gzip
import os
from pathlib import Path

# ==========================================
# TRANSFERIQ - DATA DOWNLOADER
# ==========================================

BASE_URL = (
    "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_FOLDER = PROJECT_ROOT / "data" / "raw"

DATASETS = [
    "players",
    "appearances",
    "player_valuations",
    "competitions",
]


def download_dataset(dataset):

    filename = f"{dataset}.csv.gz"
    destination = RAW_FOLDER / filename
    temporary_file = RAW_FOLDER / f"{filename}.part"

    if destination.exists():
        print(f"\nAlready downloaded: {filename}")
        return True

    url = BASE_URL + filename

    print(f"\nDownloading {filename}...")

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "TransferIQ/1.0"}
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:

            with open(temporary_file, "wb") as output:

                while True:
                    chunk = response.read(1024 * 1024)

                    if not chunk:
                        break

                    output.write(chunk)

        # Verify that the compressed file can be opened
        with gzip.open(temporary_file, "rb") as compressed:
            compressed.read(1)

        os.replace(temporary_file, destination)

        size_mb = destination.stat().st_size / (1024 * 1024)

        print(f"SUCCESS: {filename}")
        print(f"Compressed size: {size_mb:.2f} MB")

        return True

    except Exception as error:

        print(f"FAILED: {filename}")
        print("Reason:", error)

        if temporary_file.exists():
            temporary_file.unlink()

        return False


def main():

    RAW_FOLDER.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("          TRANSFERIQ DATA DOWNLOADER")
    print("=" * 60)

    successful = 0

    for dataset in DATASETS:

        if download_dataset(dataset):
            successful += 1

    print("\n" + "=" * 60)
    print(f"DOWNLOADS COMPLETED: {successful}/{len(DATASETS)}")
    print("=" * 60)

    if successful == len(DATASETS):
        print("ALL REQUIRED DATASETS ARE READY!")
    else:
        print("Some downloads failed. We can retry them later.")


if __name__ == "__main__":
    main()
