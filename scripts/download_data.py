"""Download the Kaggle House Prices data into data/ and verify train.csv.

Usage (from the repository root):  python scripts/download_data.py

Requires the Kaggle CLI (pip install kaggle), an API token in ~/.kaggle/kaggle.json
(or the KAGGLE_USERNAME / KAGGLE_KEY environment variables), and that you have joined the
competition on its Kaggle page (accepted the rules). Works on Windows, macOS and Linux:
the archive is extracted with Python, so no `unzip` command is needed.
"""
import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

COMPETITION = "house-prices-advanced-regression-techniques"
EXPECTED_SHA1 = "585e9cc93e70b39160e7921475f9bcd7d31219ce"  # original Kaggle train.csv
DATA = Path(__file__).resolve().parents[1] / "data"


def sha1(path):
    return hashlib.sha1(path.read_bytes()).hexdigest()


def main():
    DATA.mkdir(exist_ok=True)
    train = DATA / "train.csv"
    if not train.exists():
        kaggle = shutil.which("kaggle")
        if kaggle is None:
            sys.exit("Kaggle CLI not found: run  pip install kaggle  (or download train.csv manually into data/).")
        cmd = [kaggle, "competitions", "download", "-c", COMPETITION, "-p", str(DATA)]
        print("Running:", " ".join(cmd))
        try:
            subprocess.run(cmd, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            sys.exit("Kaggle download failed. Check that the kaggle package is installed, your API token is set, "
                     f"and you joined the competition: https://www.kaggle.com/competitions/{COMPETITION}\n"
                     "Alternatively download train.csv manually from the Data tab into data/.")
        with zipfile.ZipFile(DATA / f"{COMPETITION}.zip") as z:
            z.extractall(DATA)
    got = sha1(train)
    if got != EXPECTED_SHA1:
        sys.exit(f"data/train.csv SHA-1 is {got}, expected {EXPECTED_SHA1}: not the original Kaggle file.")
    print(f"OK: {train} matches the original Kaggle file (SHA-1 {got}).")


if __name__ == "__main__":
    main()
