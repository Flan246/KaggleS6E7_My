"""Download Kaggle Playground Series S6E7 data.

Usage:
    python src/download_data.py

Requires Kaggle API credentials at ~/.kaggle/kaggle.json.
See README.md for setup instructions.
"""
import os
from pathlib import Path

import kagglehub

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("Downloading competition files...")
    path = kagglehub.competition_download("playground-series-s6e7")
    print("Downloaded to:", path)

    # If kagglehub returns a path outside our project, note it;
    # otherwise symlink or copy here if useful.
    return path


if __name__ == "__main__":
    main()
