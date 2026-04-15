from __future__ import annotations

import numpy as np
import pandas as pd


DEFAULT_FEATURE_COLUMNS = [
    "track_popularity",
    "artist_popularity",
    "artist_followers",
    "duration_min",
    "album_release_year",
    "genre_count",
    "explicit",
]


class ContentRecommender:
    def __init__(self, tracks_df: pd.DataFrame, feature_columns: list[str] | None = None):
        self.tracks_df = tracks_df.copy()
        self.feature_columns = feature_columns or DEFAULT_FEATURE_COLUMNS
        self.feature_columns = [
            column for column in self.feature_columns if column in self.tracks_df.columns
        ]
        if not self.feature_columns:
            raise ValueError("No usable numeric feature columns found for recommendations.")

        self.feature_matrix = self._build_feature_matrix()

    def _build_feature_matrix(self) -> np.ndarray:
        feature_df = self.tracks_df[self.feature_columns].apply(pd.to_numeric, errors="coerce")
        feature_df = feature_df.fillna(feature_df.median(numeric_only=True))
        matrix = feature_df.to_numpy(dtype=float)

        means = matrix.mean(axis=0)
        stds = matrix.std(axis=0)
        stds[stds == 0] = 1.0
        normalized = (matrix - means) / stds

        genre_matrix = self._build_genre_matrix()
        artist_matrix = self._build_artist_matrix()
        combined = np.hstack([normalized, genre_matrix, artist_matrix])

        norms = np.linalg.norm(combined, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return combined / norms

    def _build_genre_matrix(self) -> np.ndarray:
        genres = self.tracks_df.get("artist_genres")
        if genres is None:
            return np.zeros((len(self.tracks_df), 0))

        tokenized = []
        token_counts: dict[str, int] = {}
        for value in genres.fillna("").astype(str):
            tokens = [part.strip().lower() for part in value.split(",") if part.strip()]
            tokenized.append(tokens)
            for token in set(tokens):
                token_counts[token] = token_counts.get(token, 0) + 1

        top_tokens = [
            token
            for token, _ in sorted(token_counts.items(), key=lambda item: (-item[1], item[0]))[:20]
        ]
        if not top_tokens:
            return np.zeros((len(self.tracks_df), 0))

        matrix = np.zeros((len(self.tracks_df), len(top_tokens)), dtype=float)
        for row_index, tokens in enumerate(tokenized):
            token_set = set(tokens)
            for column_index, token in enumerate(top_tokens):
                matrix[row_index, column_index] = 1.0 if token in token_set else 0.0
        return matrix

    def _build_artist_matrix(self) -> np.ndarray:
        artist_ids = self.tracks_df.get("artist_id")
        if artist_ids is None:
            return np.zeros((len(self.tracks_df), 0))

        counts = artist_ids.fillna("").astype(str).value_counts()
        top_artists = [artist for artist in counts.index.tolist()[:15] if artist]
        if not top_artists:
            return np.zeros((len(self.tracks_df), 0))

        matrix = np.zeros((len(self.tracks_df), len(top_artists)), dtype=float)
        values = artist_ids.fillna("").astype(str).tolist()
        for row_index, artist_id in enumerate(values):
            for column_index, top_artist in enumerate(top_artists):
                matrix[row_index, column_index] = 1.0 if artist_id == top_artist else 0.0
        return matrix

    def recommend_by_track_id(self, track_id: str, *, top_k: int = 10) -> pd.DataFrame:
        matches = self.tracks_df.index[self.tracks_df["track_id"] == track_id].tolist()
        if not matches:
            raise ValueError(f"Track id not found in dataset: {track_id}")
        return self._recommend_from_index(matches[0], top_k=top_k)

    def recommend_by_track_name(self, track_name: str, *, top_k: int = 10) -> pd.DataFrame:
        mask = self.tracks_df["track_name"].str.contains(track_name, case=False, na=False)
        matches = self.tracks_df.index[mask].tolist()
        if not matches:
            raise ValueError(f"No track found matching name: {track_name}")
        return self._recommend_from_index(matches[0], top_k=top_k)

    def _recommend_from_index(self, seed_index: int, *, top_k: int) -> pd.DataFrame:
        seed_vector = self.feature_matrix[seed_index]
        scores = self.feature_matrix @ seed_vector

        results = self.tracks_df.copy()
        results["similarity_score"] = scores
        results = results.drop(index=seed_index)
        results = results.sort_values(
            by=["similarity_score", "track_popularity"],
            ascending=[False, False],
        )
        return results.head(top_k).reset_index(drop=True)
