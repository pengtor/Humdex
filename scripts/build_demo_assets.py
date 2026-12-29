import argparse
import shutil
from pathlib import Path

import numpy as np

from music_search_engine.config import AUDIO_DIR, EMBEDDINGS_PATH, TRACK_IDS_PATH
from music_search_engine.data import audio_path, load_small_tracks
from music_search_engine.embeddings import save_array
from music_search_engine.index import build_faiss_index, save_index
from music_search_engine.preview_audio import transcode_audio
from music_search_engine.setups import ADAPTER_DIR


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build compact demo assets for Hugging Face Spaces."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("demo_assets"),
        help="Directory that will contain a data/ folder.",
    )
    parser.add_argument(
        "--split",
        choices=["test", "validation"],
        default="test",
        help="FMA split to include in the demo.",
    )
    return parser.parse_args()


def subset_arrays(embeddings_path, track_ids_path, selected_ids):
    embeddings = np.load(embeddings_path).astype(np.float32)
    track_ids = np.load(track_ids_path)
    mask = np.isin(track_ids, list(selected_ids))
    return embeddings[mask], track_ids[mask]


def write_setup(setup_dir, embeddings, track_ids):
    setup_dir.mkdir(parents=True, exist_ok=True)
    save_array(setup_dir / "audio_embeddings.npy", embeddings, np.float32)
    save_array(setup_dir / "track_ids.npy", track_ids, np.int64)
    save_index(build_faiss_index(embeddings), setup_dir / "faiss.index")


def main():
    args = parse_args()
    output_dir = args.output_dir
    data_dir = output_dir / "data"
    processed_dir = data_dir / "processed"
    raw_dir = data_dir / "raw"

    tracks = load_small_tracks()
    split_tracks = tracks[tracks[("set", "split")] == args.split]
    selected_ids = {int(track_id) for track_id in split_tracks.index}
    if not selected_ids:
        raise SystemExit(f"No tracks found for split {args.split}.")

    metadata_path = raw_dir / "fma_metadata" / "tracks.csv"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    split_tracks.to_csv(metadata_path)

    audio_root = raw_dir / "fma_small"
    written = 0
    failed = []
    for track_id in split_tracks.index:
        source = audio_path(int(track_id))
        target = audio_root / source.relative_to(AUDIO_DIR)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.stat().st_size > 0:
            written += 1
            continue
        preview = transcode_audio(source, target, track_label=f"{int(track_id):06d}")
        if preview is None:
            failed.append(f"{int(track_id):06d}")
        else:
            written += 1

    baseline_embeddings, baseline_ids = subset_arrays(
        EMBEDDINGS_PATH, TRACK_IDS_PATH, selected_ids
    )
    write_setup(
        processed_dir,
        baseline_embeddings,
        baseline_ids,
    )

    adapter_embeddings, adapter_ids = subset_arrays(
        ADAPTER_DIR / "audio_embeddings.npy",
        ADAPTER_DIR / "track_ids.npy",
        selected_ids,
    )
    adapter_out = processed_dir / "adapter"
    write_setup(
        adapter_out,
        adapter_embeddings,
        adapter_ids,
    )
    shutil.copy2(ADAPTER_DIR / "adapter.pt", adapter_out / "adapter.pt")
    shutil.copy2(
        ADAPTER_DIR / "training_log.json",
        adapter_out / "training_log.json",
    )

    total_bytes = sum(
        path.stat().st_size for path in output_dir.rglob("*") if path.is_file()
    )
    print(
        f"Wrote {written} {args.split} tracks to {output_dir} "
        f"({total_bytes / 1024 / 1024:.1f} MB)"
    )
    if failed:
        print(f"Failed to transcode {len(failed)} tracks: {', '.join(failed)}")


if __name__ == "__main__":
    main()
