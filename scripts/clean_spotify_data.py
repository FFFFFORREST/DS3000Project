from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from spotify_project.data_pipeline import clean_tracks_dataframe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean a raw Spotify CSV.")
    parser.add_argument(
        "--input",
        default="data/raw/spotify_playlist_raw.csv",
        help="Path to the raw CSV",
    )
    parser.add_argument(
        "--output",
        default="data/processed/spotify_tracks_clean.csv",
        help="Path to write the cleaned CSV",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_df = pd.read_csv(args.input)
    cleaned_df = clean_tracks_dataframe(raw_df)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(output_path, index=False)

    print(f"Saved {len(cleaned_df)} cleaned rows to {output_path}")


if __name__ == "__main__":
    main()

