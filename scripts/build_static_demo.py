"""Build the static Hugging Face Space demo in space_static/.

Writes the 800 test-split search vectors (best setup, adapter applied to the
audio side) as float16 to ``space_static/embeddings.bin``, track metadata to
``space_static/tracks.json``, 64 kbps MP3 previews for those 800 tracks to
``space_static/audio/``, and precomputed example results to
``space_static/results.json`` / ``results.js``.
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from music_search_engine.clap import embed_queries
from music_search_engine.data import audio_path
from music_search_engine.engine import SearchEngine
from music_search_engine.preview_audio import transcode_audio

DEFAULT_OUTPUT_DIR = Path("space_static")
TOP_K = 10
AUDIO_BITRATE = "64k"
PREVIEW_SECONDS = 28
EMBEDDING_DIM = 512

EXAMPLE_QUERIES = [
    # Genre queries
    "rock",
    "hip hop beat",
    "electronic",
    "folk",
    "experimental",
    "instrumental",
    "international",
    "pop",
    # Descriptive / mood / tag queries
    "chill acoustic guitar",
    "aggressive drums",
    "dreamy synths",
    "sad piano",
    "upbeat electronic dance",
    "calm ambient music",
    "energetic rock anthem",
    "happy pop song",
    "dark electronic",
    "soft folk ballad",
    "lofi chill beat",
    "epic orchestral",
    "groovy funk",
    "celtic fiddle",
    "8bit video game music",
    "slow blues guitar",
    "uplifting house",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build the static Humdex demo site."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the static site (default: space_static).",
    )
    parser.add_argument(
        "--skip-audio",
        action="store_true",
        help="Do not re-encode audio previews (useful for quick result-only rebuilds).",
    )
    return parser.parse_args()


def clean_text(value, fallback="Unknown"):
    if pd.isna(value):
        return fallback
    text = str(value).strip()
    return text if text else fallback


def normalize_rows(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.maximum(norms, 1e-12)).astype(np.float32)


def build_track_rows(test_ids, tracks):
    rows = []
    for track_id in test_ids:
        tid = int(track_id)
        rows.append(
            {
                "track_id": f"{tid:06d}",
                "title": clean_text(tracks.loc[tid, ("track", "title")]),
                "artist": clean_text(tracks.loc[tid, ("artist", "name")]),
                "genre": clean_text(tracks.loc[tid, ("track", "genre_top")]),
                "license": clean_text(tracks.loc[tid, ("track", "license")]),
                "audio": f"audio/{tid:06d}.mp3",
            }
        )
    return rows


def encode_audio(test_ids, audio_dir, skip=False):
    audio_dir.mkdir(parents=True, exist_ok=True)
    wanted = {f"{int(tid):06d}.mp3" for tid in test_ids}

    for existing in audio_dir.glob("*.mp3"):
        if existing.name not in wanted:
            existing.unlink()

    if skip:
        print("Skipping audio re-encode (--skip-audio).")
        return 0, []

    def work(track_id):
        tid = int(track_id)
        source = audio_path(tid)
        target = audio_dir / f"{tid:06d}.mp3"
        result = transcode_audio(
            source,
            target,
            track_label=f"{tid:06d}",
            bitrate=AUDIO_BITRATE,
            max_seconds=PREVIEW_SECONDS,
        )
        return f"{tid:06d}" if result is None else None

    written = 0
    failed = []
    total = len(test_ids)
    workers = min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, tid) for tid in test_ids]
        for done, future in enumerate(as_completed(futures), start=1):
            failed_id = future.result()
            if failed_id is None:
                written += 1
            else:
                failed.append(failed_id)
            if done % 100 == 0 or done == total:
                print(f"  audio {done}/{total}", flush=True)
    return written, failed


def write_results(output_dir, payload):
    output_dir.mkdir(parents=True, exist_ok=True)
    json_text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    (output_dir / "results.json").write_text(json_text, encoding="utf-8")
    (output_dir / "results.js").write_text(
        "window.HUMDEX_RESULTS = " + json.dumps(payload, ensure_ascii=False) + ";\n",
        encoding="utf-8",
    )


def directory_bytes(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main():
    args = parse_args()
    output_dir = args.output_dir
    audio_dir = output_dir / "audio"

    engine = SearchEngine("best")
    setup = engine.setup
    tracks = engine.tracks
    split = tracks[tracks[("set", "split")] == "test"]
    test_ids = [int(tid) for tid in split.index]
    if len(test_ids) != 800:
        raise SystemExit(f"Expected 800 test-split tracks, found {len(test_ids)}.")

    all_embeddings = np.load(setup.embeddings_path).astype(np.float32)
    all_track_ids = np.load(setup.track_ids_path)
    row_by_id = {int(tid): row for row, tid in enumerate(all_track_ids)}
    missing = [tid for tid in test_ids if tid not in row_by_id]
    if missing:
        raise SystemExit(f"Missing {len(missing)} test tracks in {setup.embeddings_path}.")

    rows = [row_by_id[tid] for tid in test_ids]
    vectors = normalize_rows(all_embeddings[rows])
    if vectors.shape != (len(test_ids), EMBEDDING_DIM):
        raise SystemExit(
            f"Unexpected embedding shape {vectors.shape}; expected "
            f"({len(test_ids)}, {EMBEDDING_DIM})."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    vectors.astype("<f2").tofile(output_dir / "embeddings.bin")

    track_rows = build_track_rows(test_ids, tracks)
    (output_dir / "tracks.json").write_text(
        json.dumps(track_rows, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Wrote embeddings.bin ({len(test_ids)} x {EMBEDDING_DIM}, float16) "
        f"and tracks.json"
    )

    # Precompute the example queries over the same 800 test vectors using the
    # Python best setup's ensemble text embeddings.
    query_embeddings = embed_queries(
        engine.model,
        engine.processor,
        EXAMPLE_QUERIES,
        engine.device,
        setup.prompt_mode,
    )
    scores_matrix = vectors @ query_embeddings.T
    query_entries = []
    for q_index, query in enumerate(EXAMPLE_QUERIES):
        scores = scores_matrix[:, q_index]
        top = np.argsort(-scores, kind="stable")[:TOP_K]
        results = []
        for rank, position in enumerate(top, start=1):
            track = track_rows[int(position)]
            results.append(
                {
                    "rank": rank,
                    "track_id": track["track_id"],
                    "title": track["title"],
                    "artist": track["artist"],
                    "genre": track["genre"],
                    "score": round(float(scores[position]), 4),
                    "license": track["license"],
                    "audio": track["audio"],
                }
            )
        query_entries.append({"query": query, "results": results})
    payload = {
        "setup": "best",
        "model": setup.model,
        "prompt_mode": setup.prompt_mode,
        "universe": "test",
        "num_tracks": len(test_ids),
        "top_k": TOP_K,
        "queries": query_entries,
    }
    write_results(output_dir, payload)
    print(f"Wrote precomputed results for {len(EXAMPLE_QUERIES)} queries")

    written, failed = encode_audio(test_ids, audio_dir, skip=args.skip_audio)
    if failed:
        raise SystemExit(
            f"Failed to transcode {len(failed)} tracks: {', '.join(failed[:20])}"
        )
    if not args.skip_audio:
        print(
            f"Re-encoded {written} tracks at {AUDIO_BITRATE} "
            f"({PREVIEW_SECONDS}s previews) to {audio_dir}"
        )

    audio_bytes = directory_bytes(audio_dir)
    embeddings_bytes = (output_dir / "embeddings.bin").stat().st_size
    total_bytes = directory_bytes(output_dir)
    print("\nSizes")
    print(f"  audio ({AUDIO_BITRATE}):  {audio_bytes / 1e6:6.1f} MB")
    print(f"  embeddings.bin:      {embeddings_bytes / 1e6:6.2f} MB")
    print(f"  total {output_dir}:  {total_bytes / 1e6:6.1f} MB")
    if total_bytes > 400 * 1e6:
        print("Warning: total size exceeds ~400 MB.")


if __name__ == "__main__":
    main()
