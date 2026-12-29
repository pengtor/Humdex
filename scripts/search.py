import argparse
import subprocess

import pandas as pd

from music_search_engine.engine import SearchEngine
from music_search_engine.setups import SETUPS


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
    engine = SearchEngine(args.setup)
    results = engine.search(args.query, args.k)

    if not results:
        print("No results.")
        return

    columns = [
        "rank",
        "score",
        "track_id",
        "title",
        "artist",
        "genre_top",
        "path",
    ]
    frame = pd.DataFrame(results)[columns]
    print(frame.to_string(index=False), flush=True)

    if args.play:
        try:
            subprocess.run(["mpv", results[0]["path"]], check=False)
        except FileNotFoundError:
            print("mpv not found. Add it to the dev shell or install it.")


if __name__ == "__main__":
    main()
