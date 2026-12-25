import random
from pathlib import Path

import librosa
import pandas as pd

METADATA_DIR = Path("data/raw/fma_metadata")
AUDIO_DIR = Path("data/raw/fma_small")
BROKEN_LOG = Path("eval/broken_files.txt")
MIN_SECONDS = 25.0


def audio_path(track_id):
    name = f"{int(track_id):06d}"
    return AUDIO_DIR / name[:3] / f"{name}.mp3"


tracks = pd.read_csv(METADATA_DIR / "tracks.csv", header=[0, 1], index_col=0)
small = tracks[tracks[("set", "subset")] == "small"]
track_ids = sorted(int(track_id) for track_id in small.index)

BROKEN_LOG.parent.mkdir(parents=True, exist_ok=True)

loaded_files = []
broken = []

with BROKEN_LOG.open("w") as log:
    for checked, track_id in enumerate(track_ids, start=1):
        path = audio_path(track_id)

        try:
            y, sr = librosa.load(path, sr=None, mono=False)
            duration = y.shape[-1] / sr
            channels = 1 if y.ndim == 1 else y.shape[0]
        except (OSError, EOFError, RuntimeError, ValueError) as exc:
            reason = f"load failed: {type(exc).__name__}: {exc}"
            reason = reason.replace("\n", " ").replace("\t", " ")[:200]
            log.write(f"{track_id}\t{reason}\n")
            broken.append(track_id)
            continue

        loaded_files.append((track_id, sr, channels))

        if duration < MIN_SECONDS:
            reason = f"duration {duration:.2f}s < {MIN_SECONDS:.0f}s"
            log.write(f"{track_id}\t{reason}\n")
            broken.append(track_id)

        if checked % 1000 == 0:
            print(f"Checked {checked}/{len(track_ids)}...", flush=True)

print(f"Total checked: {len(track_ids)}")
print(f"Number broken: {len(broken)}")
print(f"Broken-file log: {BROKEN_LOG}")

random.seed(42)
print("\nSample rate / channels for 5 random files:")
for track_id, sr, channels in random.sample(loaded_files, min(5, len(loaded_files))):
    print(f"  {track_id:06d}.mp3  sample_rate={sr}  channels={channels}")
