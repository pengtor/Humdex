import argparse
import time

import numpy as np
from tqdm import tqdm

from music_search_engine.clap import embed_audio_batch, load_clap
from music_search_engine.config import EMBEDDINGS_PATH, TRACK_IDS_PATH
from music_search_engine.data import (
    load_broken_ids,
    load_middle_clip,
    load_small_tracks,
)
from music_search_engine.embeddings import load_embeddings, save_embeddings


def parse_args():
    parser = argparse.ArgumentParser(description="Embed FMA small tracks with CLAP.")
    parser.add_argument(
        "--limit", type=int, default=None, help="Embed at most this many tracks."
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Tracks per batch.")
    parser.add_argument(
        "--save-every",
        type=int,
        default=100,
        help="Save the checkpoint after this many new tracks.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    tracks = load_small_tracks()
    broken = load_broken_ids()
    all_track_ids = [
        int(track_id)
        for track_id in sorted(tracks.index)
        if int(track_id) not in broken
    ]
    target_ids = (
        all_track_ids[: args.limit] if args.limit is not None else all_track_ids
    )

    # The two .npy files are the checkpoint and must stay in sync.
    if EMBEDDINGS_PATH.exists() and TRACK_IDS_PATH.exists():
        embeddings, saved_ids = load_embeddings()
        done_ids = [int(track_id) for track_id in saved_ids]

        # Resume only when the saved tracks are in the normal FMA order.
        if done_ids != all_track_ids[: len(done_ids)]:
            raise SystemExit(
                "Existing track_ids.npy is not a prefix of the FMA small order. "
                "Delete data/processed/audio_embeddings.npy and track_ids.npy to restart."
            )
        print(f"Resuming with {len(done_ids)} tracks already embedded.")
    elif EMBEDDINGS_PATH.exists() or TRACK_IDS_PATH.exists():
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

    print(f"Tracks to embed: {len(remaining)}")

    # Model loading can download weights the first time.
    start = time.perf_counter()
    model, processor, device = load_clap()
    load_end = time.perf_counter()
    print(f"Device: {device}")

    processed = 0
    since_save = 0
    dirty = False

    try:
        with tqdm(total=len(remaining), unit="track") as progress:
            for offset in range(0, len(remaining), args.batch_size):
                batch_ids = remaining[offset : offset + args.batch_size]
                clips = [load_middle_clip(track_id) for track_id in batch_ids]
                batch_embeddings = embed_audio_batch(model, processor, clips, device)

                if embeddings.size == 0:
                    embeddings = batch_embeddings
                else:
                    if embeddings.shape[1] != batch_embeddings.shape[1]:
                        raise ValueError(
                            "Existing embeddings have a different dimension than CLAP output."
                        )
                    embeddings = np.concatenate([embeddings, batch_embeddings], axis=0)
                done_ids.extend(batch_ids)
                processed += len(batch_ids)
                since_save += len(batch_ids)
                dirty = True

                progress.update(len(batch_ids))

                if since_save >= args.save_every:
                    save_embeddings(embeddings, done_ids)
                    since_save = 0
                    dirty = False
    except KeyboardInterrupt:
        print("\nInterrupted; saving partial progress.")
    finally:
        if dirty:
            save_embeddings(embeddings, done_ids)

    end = time.perf_counter()
    embed_time = end - load_end
    rate = processed / embed_time if embed_time else 0.0
    print(f"\nEmbedded {processed} new tracks.")
    print(f"Model load: {load_end - start:.1f}s")
    print(f"Embedding time: {embed_time:.1f}s")
    print(f"Total time: {end - start:.1f}s")
    print(f"Tracks/sec: {rate:.2f}")
    print(f"Saved {len(done_ids)} embeddings to {EMBEDDINGS_PATH}")


if __name__ == "__main__":
    main()
