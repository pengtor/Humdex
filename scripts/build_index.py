import argparse
from pathlib import Path

import numpy as np

from music_search_engine.config import (
    EMBEDDINGS_PATH,
    INDEX_PATH,
    TRACK_IDS_PATH,
)
from music_search_engine.embeddings import save_array
from music_search_engine.index import build_faiss_index, save_index


def parse_args():
    parser = argparse.ArgumentParser(description="Build a FAISS index from embeddings.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--embeddings",
        type=Path,
        default=None,
        help=f"Embedding .npy file (default {EMBEDDINGS_PATH}).",
    )
    source.add_argument(
        "--chunks",
        type=Path,
        default=None,
        help="Chunk embeddings with shape (tracks, 3, dim).",
    )
    parser.add_argument(
        "--pool",
        choices=["middle", "mean", "max"],
        default="mean",
        help="How to pool chunks when using --chunks.",
    )
    parser.add_argument(
        "--track-ids",
        type=Path,
        default=TRACK_IDS_PATH,
        help="Track id array matching the embedding rows.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=INDEX_PATH,
        help="FAISS index path to write.",
    )
    parser.add_argument(
        "--save-embeddings",
        type=Path,
        default=None,
        help="Optionally save the (pooled, normalized) embeddings here.",
    )
    return parser.parse_args()


def pool_chunks(chunks, mode):
    """Pool (tracks, 3, dim) chunks and L2-normalize the result."""
    if mode == "middle":
        pooled = chunks[:, 1, :]
    elif mode == "mean":
        pooled = chunks.mean(axis=1)
    elif mode == "max":
        pooled = chunks.max(axis=1)
    else:
        raise ValueError(f"Unknown chunk pool mode: {mode}")
    norm = np.linalg.norm(pooled, axis=1, keepdims=True)
    return (pooled / np.maximum(norm, 1e-12)).astype(np.float32)


def main():
    args = parse_args()
    track_ids = np.load(args.track_ids)

    if args.chunks is not None:
        chunks = np.load(args.chunks)
        if chunks.ndim != 3 or chunks.shape[1] != 3:
            raise SystemExit(
                f"Expected chunk embeddings shaped (tracks, 3, dim), got {chunks.shape}."
            )
        embeddings = pool_chunks(chunks, args.pool)
        description = f"{args.chunks} pooled with {args.pool}"
    else:
        embeddings_path = args.embeddings or EMBEDDINGS_PATH
        embeddings = np.load(embeddings_path)
        description = str(embeddings_path)
        if args.save_embeddings is not None:
            norm = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = (embeddings / np.maximum(norm, 1e-12)).astype(np.float32)

    if len(embeddings) != len(track_ids):
        raise SystemExit(
            f"Embeddings ({len(embeddings)}) and track ids ({len(track_ids)}) differ."
        )

    if args.save_embeddings is not None:
        save_array(args.save_embeddings, embeddings, np.float32)
        print(f"Saved pooled embeddings to {args.save_embeddings}")

    index = build_faiss_index(embeddings)
    save_index(index, args.output)

    print(f"Embeddings: {description} ({len(track_ids)} tracks)")
    print(f"Index: IndexFlatIP with {index.ntotal} vectors, dimension {index.d}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
