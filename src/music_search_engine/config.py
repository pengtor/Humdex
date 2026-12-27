import os
from pathlib import Path

# Keep the CLAP download on the data drive, off the nearly-full root partition.
HF_HOME = "/mnt/windows/hf_cache"
os.environ.setdefault("HF_HOME", HF_HOME)

DATA_DIR = Path("data")
METADATA_DIR = DATA_DIR / "raw" / "fma_metadata"
AUDIO_DIR = DATA_DIR / "raw" / "fma_small"
PROCESSED_DIR = DATA_DIR / "processed"

TRACKS_CSV = METADATA_DIR / "tracks.csv"
ECHONEST_CSV = METADATA_DIR / "echonest.csv"
BROKEN_FILES = Path("eval/broken_files.txt")

EVAL_DIR = Path("eval")
QUERIES_PATH = EVAL_DIR / "queries.json"
RESULTS_DIR = EVAL_DIR / "results"

EMBEDDINGS_PATH = PROCESSED_DIR / "audio_embeddings.npy"
TRACK_IDS_PATH = PROCESSED_DIR / "track_ids.npy"
INDEX_PATH = PROCESSED_DIR / "faiss.index"

MODEL_NAME = "laion/larger_clap_music"
SAMPLE_RATE = 48000
CLIP_SECONDS = 10
