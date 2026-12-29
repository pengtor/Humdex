import ast
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

from .config import (
    AUDIO_DIR,
    BROKEN_FILES,
    CHUNK_SECONDS,
    CLIP_SECONDS,
    DATA_DIR,
    SAMPLE_RATE,
    TRACKS_CSV,
)

AUDIO_DIRS = {
    "small": AUDIO_DIR,
    "medium": DATA_DIR / "raw" / "fma_medium",
}


def load_tracks(subset="small"):
    tracks = pd.read_csv(TRACKS_CSV, header=[0, 1], index_col=0)
    return tracks[tracks[("set", "subset")] == subset]


def load_small_tracks():
    return load_tracks("small")


def audio_path(track_id, subset="small"):
    name = f"{int(track_id):06d}"
    return AUDIO_DIRS[subset] / name[:3] / f"{name}.mp3"


def parse_tags(value):
    """Parse a pandas FMA tags cell (a Python list saved as text)."""
    if pd.isna(value):
        return []
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    return parsed if isinstance(parsed, list) else []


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


def _target_samples(seconds):
    return int(seconds * SAMPLE_RATE)


def load_middle_clip(track_id, subset="small"):
    y, _ = librosa.load(audio_path(track_id, subset), sr=SAMPLE_RATE, mono=True)
    target = _target_samples(CLIP_SECONDS)
    if len(y) <= target:
        return y.astype(np.float32)

    start = (len(y) - target) // 2
    return y[start : start + target].astype(np.float32)


def load_chunk_clips(track_id, seconds=CHUNK_SECONDS, subset="small"):
    """Load one track once, then return its start, middle and end clips.

    Short tracks reuse the available audio for all three chunks; this keeps
    the array shape (3, samples) without padding artificial silence.
    """
    y, _ = librosa.load(audio_path(track_id, subset), sr=SAMPLE_RATE, mono=True)
    y = y.astype(np.float32)
    target = _target_samples(seconds)
    if len(y) <= target:
        return [y, y, y]

    start = 0
    middle = (len(y) - target) // 2
    end = len(y) - target
    return [
        y[start : start + target],
        y[middle : middle + target],
        y[end : end + target],
    ]
