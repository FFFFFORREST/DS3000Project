from __future__ import annotations

import argparse
import os
from pathlib import Path


os.environ.setdefault("MPLCONFIGDIR", str(Path(".mplconfig").resolve()))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EDA and save outputs to one folder.")
    parser.add_argument(
        "--input",
        default="data/processed/spotify_tracks_clean_small.csv",
        help="Path to the cleaned CSV",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Folder where summary files and plots will be written",
    )
    return parser.parse_args()


def save_summary(df: pd.DataFrame, output_dir: Path) -> None:
    summary_lines = [
        f"rows: {len(df)}",
        f"columns: {len(df.columns)}",
        f"unique_tracks: {df['track_id'].nunique() if 'track_id' in df.columns else 'n/a'}",
        f"unique_artists: {df['artist_id'].nunique() if 'artist_id' in df.columns else 'n/a'}",
        "",
        "Missing values:",
        df.isna().sum().sort_values(ascending=False).head(12).to_string(),
        "",
        "Numeric summary:",
        df.select_dtypes(include="number").describe().T.to_string(),
    ]
    (output_dir / "summary.txt").write_text("\n".join(summary_lines))


def plot_popularity(df: pd.DataFrame, output_dir: Path) -> None:
    plt.figure(figsize=(10, 5))
    sns.histplot(df["track_popularity"].dropna(), bins=25, kde=True, color="#1DB954")
    plt.title("Track Popularity Distribution")
    plt.xlabel("Track Popularity")
    plt.tight_layout()
    plt.savefig(output_dir / "track_popularity_distribution.png", dpi=200)
    plt.close()


def plot_correlation(df: pd.DataFrame, output_dir: Path) -> None:
    numeric_cols = [
        col
        for col in [
            "track_popularity",
            "artist_popularity",
            "artist_followers",
            "duration_min",
            "album_release_year",
            "genre_count",
        ]
        if col in df.columns
    ]
    plt.figure(figsize=(8, 6))
    sns.heatmap(df[numeric_cols].corr(numeric_only=True), annot=True, cmap="vlag", fmt=".2f")
    plt.title("Metadata Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_dir / "metadata_correlation_heatmap.png", dpi=200)
    plt.close()


def plot_top_artists(df: pd.DataFrame, output_dir: Path) -> None:
    top_artists = (
        df.groupby("artist_name")
        .size()
        .sort_values(ascending=False)
        .head(10)
        .reset_index(name="track_count")
    )
    plt.figure(figsize=(10, 6))
    sns.barplot(data=top_artists, x="track_count", y="artist_name", color="#1DB954")
    plt.title("Top Artists by Track Count")
    plt.xlabel("Track Count")
    plt.ylabel("Artist")
    plt.tight_layout()
    plt.savefig(output_dir / "top_artists.png", dpi=200)
    plt.close()


def plot_top_genres(df: pd.DataFrame, output_dir: Path) -> None:
    genre_counts = df["artist_genres"].fillna("").str.split(",").explode().str.strip()
    genre_counts = genre_counts[genre_counts != ""].value_counts().head(10).reset_index()
    genre_counts.columns = ["genre", "count"]

    plt.figure(figsize=(10, 6))
    sns.barplot(data=genre_counts, x="count", y="genre", color="#1DB954")
    plt.title("Top Genres in the Playlist")
    plt.xlabel("Count")
    plt.ylabel("Genre")
    plt.tight_layout()
    plt.savefig(output_dir / "top_genres.png", dpi=200)
    plt.close()


def main() -> None:
    args = parse_args()
    sns.set_theme(style="whitegrid")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input, parse_dates=["album_release_date"])

    save_summary(df, output_dir)
    plot_popularity(df, output_dir)
    plot_correlation(df, output_dir)
    plot_top_artists(df, output_dir)
    plot_top_genres(df, output_dir)

    print(f"Saved EDA outputs to {output_dir}")


if __name__ == "__main__":
    main()
