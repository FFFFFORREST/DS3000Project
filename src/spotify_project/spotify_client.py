from __future__ import annotations

import time
from typing import Any

import requests

from spotify_project.config import SpotifySettings


class SpotifyClient:
    AUTH_URL = "https://accounts.spotify.com/api/token"
    API_BASE_URL = "https://api.spotify.com/v1"

    def __init__(self, settings: SpotifySettings):
        self.settings = settings
        self.session = requests.Session()
        self._token: str | None = None
        self._token_expires_at = 0.0

    def _get_app_token(self) -> str:
        if self._token and time.time() < self._token_expires_at - 60:
            return self._token

        response = self.session.post(
            self.AUTH_URL,
            data={"grant_type": "client_credentials"},
            auth=(self.settings.client_id, self.settings.client_secret),
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()

        self._token = payload["access_token"]
        self._token_expires_at = time.time() + int(payload.get("expires_in", 3600))
        return self._token

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        token = self._get_app_token()
        response = self.session.request(
            method,
            f"{self.API_BASE_URL}{path}",
            headers={"Authorization": f"Bearer {token}"},
            params=params,
            timeout=30,
        )
        response.raise_for_status()
        return response.json()

    @staticmethod
    def _chunked(items: list[str], chunk_size: int) -> list[list[str]]:
        return [items[index : index + chunk_size] for index in range(0, len(items), chunk_size)]

    def get_playlist_tracks(self, playlist_id: str, *, market: str | None = None) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        offset = 0
        while True:
            payload = self._request(
                "GET",
                f"/playlists/{playlist_id}/tracks",
                params={
                    "limit": 100,
                    "offset": offset,
                    "market": market or self.settings.market,
                },
            )
            page_items = payload.get("items", [])
            items.extend(page_items)
            if not payload.get("next"):
                break
            offset += len(page_items)
        return items

    def get_audio_features(self, track_ids: list[str]) -> list[dict[str, Any]]:
        features: list[dict[str, Any]] = []
        for chunk in self._chunked(track_ids, 100):
            payload = self._request(
                "GET",
                "/audio-features",
                params={"ids": ",".join(chunk)},
            )
            features.extend(feature for feature in payload.get("audio_features", []) if feature)
        return features

    def get_artists(self, artist_ids: list[str]) -> list[dict[str, Any]]:
        artists: list[dict[str, Any]] = []
        unique_ids = list(dict.fromkeys(artist_ids))
        for chunk in self._chunked(unique_ids, 50):
            payload = self._request(
                "GET",
                "/artists",
                params={"ids": ",".join(chunk)},
            )
            artists.extend(artist for artist in payload.get("artists", []) if artist)
        return artists

    def search_tracks(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        payload = self._request(
            "GET",
            "/search",
            params={
                "q": query,
                "type": "track",
                "limit": limit,
                "market": self.settings.market,
            },
        )
        return payload.get("tracks", {}).get("items", [])

    def get_recommendations(
        self,
        *,
        seed_tracks: list[str] | None = None,
        seed_artists: list[str] | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": limit, "market": self.settings.market}
        if seed_tracks:
            params["seed_tracks"] = ",".join(seed_tracks[:5])
        if seed_artists:
            params["seed_artists"] = ",".join(seed_artists[:5])

        payload = self._request("GET", "/recommendations", params=params)
        return payload.get("tracks", [])

