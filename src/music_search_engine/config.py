import os
from pathlib import Path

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
QUERIES_VALIDATION_PATH = EVAL_DIR / "queries_validation.json"
RESULTS_DIR = EVAL_DIR / "results"

EMBEDDINGS_PATH = PROCESSED_DIR / "audio_embeddings.npy"
TRACK_IDS_PATH = PROCESSED_DIR / "track_ids.npy"
INDEX_PATH = PROCESSED_DIR / "faiss.index"

# Original Phase 2 checkpoint. Its published weights are collapsed (near-constant
# text and audio features), so it is kept only as the honest "before" baseline.
MODEL_NAME = "laion/larger_clap_music"
# Working conversion of the same LAION music checkpoint (see README).
CORRECTED_MODEL_NAME = "openmirlab/larger_clap_music"
# Second, smaller CLAP model used for the model comparison experiment.
ALT_MODEL_NAME = "laion/clap-htsat-unfused"

SAMPLE_RATE = 48000
CLIP_SECONDS = 10
CHUNK_SECONDS = 10
