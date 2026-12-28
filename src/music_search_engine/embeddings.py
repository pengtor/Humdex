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
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    save_array(EMBEDDINGS_PATH, embeddings, np.float32)
    save_array(TRACK_IDS_PATH, track_ids, np.int64)


def save_array(path, array, dtype=np.float32):
    """Write a numpy array atomically so interrupted runs keep a valid file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp.npy")
    np.save(temp, np.asarray(array, dtype=dtype))
    temp.replace(path)
