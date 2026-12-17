"""Download the official NOIZEUS and DEMAND datasets used by the project."""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

DATASETS = [
    (
        "NOIZEUS clean speech",
        "https://ecs.utdallas.edu/loizou/speech/noizeus/clean.zip",
        DATA_DIR / "noizeus_clean.zip",
        DATA_DIR / "noizeus_clean",
    ),
    (
        "DEMAND DLIVING 16 kHz",
        "https://zenodo.org/records/1227121/files/DLIVING_16k.zip?download=1",
        DATA_DIR / "demand_dliving_16k.zip",
        DATA_DIR / "demand_dliving",
    ),
]


def download_and_extract(name: str, url: str, archive: Path, destination: Path) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading", name)
    urllib.request.urlretrieve(url, archive)
    if destination.exists():
        shutil.rmtree(destination)
    with zipfile.ZipFile(archive, "r") as zip_file:
        zip_file.extractall(destination)
    print("Extracted", destination)


def main() -> None:
    for name, url, archive, destination in DATASETS:
        download_and_extract(name, url, archive, destination)


if __name__ == "__main__":
    main()
