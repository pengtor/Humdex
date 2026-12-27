from pathlib import Path

import librosa
import numpy as np
import pandas as pd

from .config import AUDIO_DIR, BROKEN_FILES, CLIP_SECONDS, SAMPLE_RATE, TRACKS_CSV


def load_small_tracks():
    # tracks.csv has two header rows and the track ID as its index.
    tracks = pd.read_csv(TRACKS_CSV, header=[0, 1], index_col=0)
    return tracks[tracks[("set", "subset")] == "small"]


def audio_path(track_id):
    # FMA stores 000002.mp3 in folder 000.
    name = f"{int(track_id):06d}"
    return AUDIO_DIR / name[:3] / f"{name}.mp3"


def load_broken_ids(path=BROKEN_FILES):
    path = Path(path)
    if not path.exists():
        return set()

    broken = set()
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        token = line.split()[0]
        if token.isdigit():
            broken.add(int(token))
    return broken


def load_middle_clip(track_id):
    # Load at CLAP's sample rate and take the middle 10 seconds.
    y, _ = librosa.load(audio_path(track_id), sr=SAMPLE_RATE, mono=True)
    target = int(CLIP_SECONDS * SAMPLE_RATE)
    if len(y) <= target:
        return y.astype(np.float32)

    start = (len(y) - target) // 2
    return y[start : start + target].astype(np.float32)
