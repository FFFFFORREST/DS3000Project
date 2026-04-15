from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class SpotifySettings:
    client_id: str
    client_secret: str
    market: str = "US"

    @classmethod
    def from_env(cls) -> "SpotifySettings":
        client_id = os.getenv("SPOTIFY_CLIENT_ID", "").strip()
        client_secret = os.getenv("SPOTIFY_CLIENT_SECRET", "").strip()
        market = os.getenv("SPOTIFY_MARKET", "US").strip() or "US"

        missing = [
            name
            for name, value in {
                "SPOTIFY_CLIENT_ID": client_id,
                "SPOTIFY_CLIENT_SECRET": client_secret,
            }.items()
            if not value
        ]
        if missing:
            joined = ", ".join(missing)
            raise RuntimeError(f"Missing required environment variables: {joined}")

        return cls(client_id=client_id, client_secret=client_secret, market=market)

