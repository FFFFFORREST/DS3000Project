from __future__ import annotations

import argparse
from pathlib import Path

from spotify_project.config import SpotifySettings
from spotify_project.data_pipeline import enrich_tracks_dataframe, raw_playlist_to_dataframe
from spotify_project.spotify_client import SpotifyClient


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch Spotify playlist tracks and enrich them with artist metadata."
    )
    parser.add_argument("--playlist-id", required=True, help="Spotify playlist id")
    parser.add_argument(
        "--output",
        default="data/raw/spotify_playlist_raw.csv",
        help="Path to write the raw enriched CSV",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = SpotifySettings.from_env()
    client = SpotifyClient(settings)

    playlist_items = client.get_playlist_tracks(args.playlist_id)
    raw_df = raw_playlist_to_dataframe(playlist_items)
    enriched_df = enrich_tracks_dataframe(client, raw_df)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    enriched_df.to_csv(output_path, index=False)

    print(f"Saved {len(enriched_df)} rows to {output_path}")


if __name__ == "__main__":
    main()
