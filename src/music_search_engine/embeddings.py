import numpy as np

from .config import EMBEDDINGS_PATH, PROCESSED_DIR, TRACK_IDS_PATH


def load_track_ids():
    if not TRACK_IDS_PATH.exists():
        raise FileNotFoundError(
            f"No track IDs found at {TRACK_IDS_PATH}. Run scripts/embed_audio.py first."
        )
    return np.load(TRACK_IDS_PATH)


def load_embeddings():
    if not EMBEDDINGS_PATH.exists() or not TRACK_IDS_PATH.exists():
        raise FileNotFoundError(
            "No embeddings found. Run scripts/embed_audio.py first."
        )

    embeddings = np.load(EMBEDDINGS_PATH)
    track_ids = np.load(TRACK_IDS_PATH)
    if len(embeddings) != len(track_ids):
        raise ValueError(
            "audio_embeddings.npy and track_ids.npy have different lengths."
        )
    return embeddings, track_ids


def save_embeddings(embeddings, track_ids):
    # Write through temp files so an interrupted save cannot corrupt the checkpoint.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    _atomic_save(EMBEDDINGS_PATH, np.asarray(embeddings, dtype=np.float32))
    _atomic_save(TRACK_IDS_PATH, np.asarray(track_ids, dtype=np.int64))


def _atomic_save(path, array):
    temp = path.with_name(path.name + ".tmp.npy")
    np.save(temp, array)
    temp.replace(path)
