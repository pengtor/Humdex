import argparse
import json
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from music_search_engine.clap import embed_audio_batch, load_clap
from music_search_engine.config import (
    CLIP_SECONDS,
    MODEL_NAME,
    PROCESSED_DIR,
    SAMPLE_RATE,
)
from music_search_engine.data import (
    load_broken_ids,
    load_chunk_clips,
    load_middle_clip,
    load_tracks,
)
from music_search_engine.embeddings import save_array

EMBEDDING_FILES = {
    "middle": "audio_embeddings.npy",
    "chunks": "chunk_embeddings.npy",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Embed FMA small tracks with CLAP.")
    parser.add_argument(
        "--model",
        default=MODEL_NAME,
        help="Hugging Face CLAP model id or local path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROCESSED_DIR,
        help="Directory for embeddings, track ids and meta.json.",
    )
    parser.add_argument(
        "--clip-mode",
        choices=["middle", "chunks"],
        default="middle",
        help="'middle' saves one clip per track; 'chunks' saves start/middle/end.",
    )
    parser.add_argument(
        "--subset",
        choices=["small", "medium"],
        default="small",
        help="FMA subset to embed (middle aligns with the scaling demo).",
    )
    parser.add_argument(
        "--split",
        choices=["training", "validation", "test"],
        default=None,
        help="Embed only tracks from this metadata split (for split-only runs).",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Embed at most this many tracks."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Tracks per batch ('chunks' makes 3 audio inputs per track).",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=100,
        help="Save the checkpoint after this many new tracks.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    embedding_path = output_dir / EMBEDDING_FILES[args.clip_mode]
    track_ids_path = output_dir / "track_ids.npy"
    meta_path = output_dir / "meta.json"

    tracks = load_tracks(args.subset)
    broken = load_broken_ids()
    all_track_ids = [
        int(track_id)
        for track_id in sorted(tracks.index)
        if int(track_id) not in broken
    ]
    target_ids = all_track_ids
    if args.split is not None:
        split_by_id = {
            int(track_id): str(split)
            for track_id, split in tracks[("set", "split")].items()
        }
        target_ids = [
            track_id
            for track_id in target_ids
            if split_by_id.get(track_id) == args.split
        ]
    if args.limit is not None:
        target_ids = target_ids[: args.limit]

    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("model") != args.model:
            raise SystemExit(
                f"{output_dir} holds embeddings from {meta.get('model')}, "
                f"not {args.model}. Use a different --output-dir."
            )
        if meta.get("clip_mode") != args.clip_mode:
            raise SystemExit(
                f"{output_dir} holds clip_mode={meta.get('clip_mode')}, "
                f"not {args.clip_mode}. Use a different --output-dir."
            )

    if embedding_path.exists() and track_ids_path.exists():
        embeddings = np.load(embedding_path)
        saved_ids = np.load(track_ids_path)
        done_ids = [int(track_id) for track_id in saved_ids]
        if done_ids != target_ids[: len(done_ids)]:
            raise SystemExit(
                "Existing track_ids.npy is not a prefix of the requested track order. "
                "Delete both embedding files or use a different --output-dir."
            )
        if embeddings.shape[0] != len(done_ids):
            raise SystemExit(
                "Embedding array length does not match track_ids.npy. "
                "Delete both files to restart."
            )
        print(f"Resuming with {len(done_ids)} tracks already embedded.")
    elif embedding_path.exists() or track_ids_path.exists():
        raise SystemExit(
            "Only one embedding checkpoint file exists. Delete both files and restart."
        )
    else:
        embeddings = np.empty((0, 0), dtype=np.float32)
        done_ids = []

    done = set(done_ids)
    remaining = [track_id for track_id in target_ids if track_id not in done]
    if not remaining:
        print(f"No new tracks to embed ({len(done_ids)} already saved).")
        return

    print(f"Model: {args.model}")
    print(f"Clip mode: {args.clip_mode}")
    print(f"Split: {args.split or 'all'}")
    print(f"Tracks to embed: {len(remaining)}")

    start = time.perf_counter()
    model, processor, device = load_clap(args.model)
    load_end = time.perf_counter()
    print(f"Device: {device}")

    processed = 0
    since_save = 0
    dirty = False

    def save_progress():
        save_array(embedding_path, embeddings, np.float32)
        save_array(track_ids_path, done_ids, np.int64)
        meta = {
            "model": args.model,
            "clip_mode": args.clip_mode,
            "split": args.split,
            "subset": args.subset,
            "sample_rate": SAMPLE_RATE,
            "clip_seconds": CLIP_SECONDS,
            "num_tracks": len(done_ids),
            "embedding_file": embedding_path.name,
            "embedding_shape": list(embeddings.shape),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    try:
        with tqdm(total=len(remaining), unit="track") as progress:
            for offset in range(0, len(remaining), args.batch_size):
                batch_ids = remaining[offset : offset + args.batch_size]
                if args.clip_mode == "middle":
                    clips = [
                        load_middle_clip(track_id, args.subset)
                        for track_id in batch_ids
                    ]
                    batch_embeddings = embed_audio_batch(
                        model, processor, clips, device
                    )
                else:
                    # Load each file once, then embed its three 10s windows
                    # together (3 * batch_size audio inputs in one forward pass).
                    clips = []
                    for track_id in batch_ids:
                        clips.extend(load_chunk_clips(track_id, subset=args.subset))
                    flat = embed_audio_batch(model, processor, clips, device)
                    batch_embeddings = flat.reshape(len(batch_ids), 3, -1)

                if embeddings.size == 0:
                    embeddings = batch_embeddings
                else:
                    if embeddings.shape[1:] != batch_embeddings.shape[1:]:
                        raise ValueError(
                            "Existing embeddings have a different shape than CLAP output."
                        )
                    embeddings = np.concatenate([embeddings, batch_embeddings], axis=0)
                done_ids.extend(batch_ids)
                processed += len(batch_ids)
                since_save += len(batch_ids)
                dirty = True

                progress.update(len(batch_ids))

                if since_save >= args.save_every:
                    save_progress()
                    since_save = 0
                    dirty = False
    except KeyboardInterrupt:
        print("\nInterrupted; saving partial progress.")
    finally:
        if dirty:
            save_progress()

    end = time.perf_counter()
    embed_time = end - load_end
    rate = processed / embed_time if embed_time else 0.0
    print(f"\nEmbedded {processed} new tracks.")
    print(f"Model load: {load_end - start:.1f}s")
    print(f"Embedding time: {embed_time:.1f}s")
    print(f"Total time: {end - start:.1f}s")
    print(f"Tracks/sec: {rate:.2f}")
    print(f"Saved {len(done_ids)} embeddings to {embedding_path}")


if __name__ == "__main__":
    main()
