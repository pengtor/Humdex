"""Save a mel spectrogram for one track from each of three FMA small genres.

Run from the repo root:
    uv run python scripts/spectrograms.py

Images are written to figures/ as mel_<track_id>_<genre>.png.
"""

from pathlib import Path

import matplotlib

# Use a non-interactive backend so the script works without a display.
matplotlib.use("Agg")
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METADATA_DIR = Path("data/raw/fma_metadata")
AUDIO_DIR = Path("data/raw/fma_small")
FIGURE_DIR = Path("figures")
NUM_GENRES = 3


def audio_path(track_id):
    name = f"{int(track_id):06d}"
    return AUDIO_DIR / name[:3] / f"{name}.mp3"


# Pick the first three genres in alphabetical order, then the first loadable
# track from each genre. This is deterministic, so reruns replace the same files.
tracks = pd.read_csv(METADATA_DIR / "tracks.csv", header=[0, 1], index_col=0)
small = tracks[tracks[("set", "subset")] == "small"]
genres = sorted(small[("track", "genre_top")].dropna().unique())[:NUM_GENRES]

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

for genre in genres:
    candidates = small[small[("track", "genre_top")] == genre].sort_index()
    chosen = False

    for track_id in candidates.index:
        path = audio_path(track_id)
        if not path.exists():
            continue

        try:
            # mono=True is fine for a spectrogram; the original sample rate is
            # kept with sr=None.
            y, sr = librosa.load(path, sr=None, mono=True)
        except Exception as exc:  # noqa: BLE001 - skip corrupt files
            # Skip unreadable/corrupt files and try the next track in the genre.
            print(f"Skipping {path.name}: {type(exc).__name__}: {exc}")
            continue

        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max)

        fig, ax = plt.subplots(figsize=(12, 4))
        image = librosa.display.specshow(
            mel_db,
            sr=sr,
            x_axis="time",
            y_axis="mel",
            cmap="magma",
            ax=ax,
        )
        title = candidates.loc[track_id, ("track", "title")]
        ax.set_title(f"{genre}: track {int(track_id):06d} - {title}")
        fig.colorbar(image, ax=ax, format="%+2.0f dB")
        fig.tight_layout()

        genre_slug = genre.lower().replace("-", "_").replace(" ", "_")
        out_path = FIGURE_DIR / f"mel_{int(track_id):06d}_{genre_slug}.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"Saved {out_path}")
        chosen = True
        break

    if not chosen:
        print(f"No loadable track found for genre: {genre}")
