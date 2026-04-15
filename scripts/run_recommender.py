from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from spotify_project.recommender import ContentRecommender


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a simple content-based recommender.")
    parser.add_argument(
        "--input",
        default="data/processed/spotify_tracks_clean.csv",
        help="Path to the cleaned CSV",
    )
    parser.add_argument("--track-name", help="Seed track name", default=None)
    parser.add_argument("--track-id", help="Seed track id", default=None)
    parser.add_argument("--top-k", type=int, default=10, help="Number of recommendations")
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Folder where recommendation results will be saved",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.track_name and not args.track_id:
        raise SystemExit("Provide either --track-name or --track-id")

    df = pd.read_csv(args.input)
    recommender = ContentRecommender(df)

    if args.track_id:
        recommendations = recommender.recommend_by_track_id(args.track_id, top_k=args.top_k)
    else:
        recommendations = recommender.recommend_by_track_name(args.track_name, top_k=args.top_k)

    columns = [
        column
        for column in [
            "track_name",
            "artist_name",
            "artist_genres",
            "track_popularity",
            "artist_popularity",
            "album_release_year",
            "similarity_score",
        ]
        if column in recommendations.columns
    ]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    result_df = recommendations[columns].copy()
    result_df.to_csv(output_dir / "recommendations.csv", index=False)
    (output_dir / "recommendations.txt").write_text(result_df.to_string(index=False))

    print(result_df.to_string(index=False))
    print(f"\nSaved recommendations to {output_dir / 'recommendations.csv'}")


if __name__ == "__main__":
    main()
