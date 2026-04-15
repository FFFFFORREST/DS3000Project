from __future__ import annotations

from typing import Any

import pandas as pd

from spotify_project.spotify_client import SpotifyClient


def _join_artist_names(artists: list[dict[str, Any]]) -> str:
    return ", ".join(artist["name"] for artist in artists if artist.get("name"))


def raw_playlist_to_dataframe(playlist_items: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for item in playlist_items:
        track = item.get("track")
        if not track or track.get("id") is None:
            continue

        artists = track.get("artists", [])
        first_artist = artists[0] if artists else {}
        album = track.get("album", {})

        rows.append(
            {
                "playlist_added_at": item.get("added_at"),
                "track_id": track.get("id"),
                "track_name": track.get("name"),
                "track_popularity": track.get("popularity"),
                "duration_ms": track.get("duration_ms"),
                "explicit": track.get("explicit"),
                "track_number": track.get("track_number"),
                "track_uri": track.get("uri"),
                "preview_url": track.get("preview_url"),
                "artist_id": first_artist.get("id"),
                "artist_name": _join_artist_names(artists),
                "album_id": album.get("id"),
                "album_name": album.get("name"),
                "album_release_date": album.get("release_date"),
                "album_total_tracks": album.get("total_tracks"),
            }
        )

    return pd.DataFrame(rows)


def enrich_tracks_dataframe(client: SpotifyClient, tracks_df: pd.DataFrame) -> pd.DataFrame:
    if tracks_df.empty:
        return tracks_df.copy()

    output = tracks_df.copy()

    artist_ids = output["artist_id"].dropna().tolist()
    artist_df = pd.DataFrame(client.get_artists(artist_ids))
    if not artist_df.empty:
        keep_artist_columns = ["id", "followers", "genres", "name", "popularity"]
        artist_df = artist_df[keep_artist_columns].copy()
        artist_df["artist_followers"] = artist_df["followers"].apply(
            lambda value: value.get("total") if isinstance(value, dict) else None
        )
        artist_df["artist_genres"] = artist_df["genres"].apply(
            lambda value: ", ".join(value) if isinstance(value, list) else None
        )
        artist_df = artist_df.rename(
            columns={
                "id": "artist_id",
                "name": "primary_artist_name",
                "popularity": "artist_popularity",
            }
        )[
            [
                "artist_id",
                "primary_artist_name",
                "artist_popularity",
                "artist_followers",
                "artist_genres",
            ]
        ]
        output = output.merge(artist_df, on="artist_id", how="left")

    return output


def clean_tracks_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    if raw_df.empty:
        return raw_df.copy()

    cleaned = raw_df.copy()
    cleaned = cleaned.drop_duplicates(subset=["track_id"]).reset_index(drop=True)

    cleaned["explicit"] = cleaned["explicit"].fillna(False).astype(int)
    cleaned["duration_min"] = cleaned["duration_ms"].div(60000).round(2)
    cleaned["album_release_date"] = pd.to_datetime(
        cleaned["album_release_date"],
        errors="coerce",
    )
    cleaned["album_release_year"] = cleaned["album_release_date"].dt.year
    if "artist_genres" in cleaned.columns:
        cleaned["artist_genres"] = cleaned["artist_genres"].fillna("").astype(str)
        cleaned["genre_count"] = cleaned["artist_genres"].apply(
            lambda value: len([part.strip() for part in value.split(",") if part.strip()])
        )
    else:
        cleaned["genre_count"] = 0

    numeric_columns = [
        "track_popularity",
        "track_number",
        "album_total_tracks",
        "artist_popularity",
        "artist_followers",
        "duration_min",
        "album_release_year",
        "genre_count",
    ]
    for column in numeric_columns:
        if column in cleaned.columns:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned = cleaned.sort_values(
        by=["track_popularity", "artist_popularity", "track_name"],
        ascending=[False, False, True],
        na_position="last",
    ).reset_index(drop=True)

    return cleaned
