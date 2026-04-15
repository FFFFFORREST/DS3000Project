# Spotify DS3000 Skeleton

Minimal project flow:

1. Fetch a public Spotify playlist
2. Clean the track and artist-metadata data
3. Save 4 EDA plots and a summary file to `outputs/`
4. Run a simple similarity-based recommender

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.template .env
```

Fill in `.env` with your Spotify app credentials.

## Run

```bash
PYTHONPATH=src python3 scripts/fetch_playlist_data.py --playlist-id 44tajyXQRPdpMyrFlf97oN --output data/raw/spotify_playlist_raw_small.csv
PYTHONPATH=src python3 scripts/clean_spotify_data.py --input data/raw/spotify_playlist_raw_small.csv --output data/processed/spotify_tracks_clean_small.csv
PYTHONPATH=src python3 scripts/run_eda.py --input data/processed/spotify_tracks_clean_small.csv --output-dir outputs
PYTHONPATH=src python3 scripts/run_recommender.py --input data/processed/spotify_tracks_clean_small.csv --track-name "That Girl" --top-k 5
```

## Deliverables

- `data/processed/spotify_tracks_clean_small.csv`
- `outputs/summary.txt`
- `outputs/*.png`
- Recommender output from `scripts/run_recommender.py`

## Current Scope

- Uses Spotify track metadata, popularity, artist popularity, followers, release year, and genres
- Does not depend on Spotify `audio-features`
