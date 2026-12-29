import argparse
import subprocess

import pandas as pd

from music_search_engine.clap import embed_query, load_clap
from music_search_engine.data import audio_path, load_small_tracks
from music_search_engine.index import search_index
from music_search_engine.setups import SETUPS, get_setup, validate_setup


def parse_args():
    parser = argparse.ArgumentParser(
        description="Search the FMA small index with text."
    )
    parser.add_argument("query", help="Text query")
    parser.add_argument(
        "--setup",
        choices=sorted(SETUPS),
        default="best",
        help="Search setup: 'best' (Phase 4 corrected model, ensemble prompt, "
        "adapter index) or 'baseline' (original Phase 2 checkpoint, raw "
        "prompt, baseline index).",
    )
    parser.add_argument("--k", type=int, default=10, help="Number of results.")
    parser.add_argument(
        "--play",
        action="store_true",
        help="Play the top result with mpv.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    setup = get_setup(args.setup)
    index, track_ids = validate_setup(setup)

    model, processor, device = load_clap(setup.model)
    query = embed_query(
        model, processor, args.query, device, setup.prompt_mode
    )
    scores, positions = search_index(index, query, args.k)

    tracks = load_small_tracks()
    rows = []
    for rank, (score, position) in enumerate(zip(scores, positions), start=1):
        if position < 0:
            continue

        track_id = int(track_ids[position])
        rows.append(
            {
                "rank": rank,
                "score": round(float(score), 4),
                "track_id": f"{track_id:06d}",
                "title": tracks.loc[track_id, ("track", "title")],
                "artist": tracks.loc[track_id, ("artist", "name")],
                "genre_top": tracks.loc[track_id, ("track", "genre_top")],
                "path": str(audio_path(track_id)),
            }
        )

    if not rows:
        print("No results.")
        return

    print(pd.DataFrame(rows).to_string(index=False), flush=True)

    if args.play:
        try:
            subprocess.run(["mpv", rows[0]["path"]], check=False)
        except FileNotFoundError:
            print("mpv not found. Add it to the dev shell or install it.")


if __name__ == "__main__":
    main()
