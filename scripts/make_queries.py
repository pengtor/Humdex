import argparse
import ast
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from music_search_engine.config import ECHONEST_CSV, EVAL_DIR, QUERIES_PATH
from music_search_engine.data import load_small_tracks

GENRE_PHRASINGS = [
    ("plain", "{genre}"),
    ("music", "{genre} music"),
    ("song", "a {genre} song"),
]
MOODS = [
    ("energy_high", "energy", True, "energetic music"),
    ("energy_low", "energy", False, "calm music"),
    ("valence_high", "valence", True, "happy music"),
    ("valence_low", "valence", False, "sad music"),
]
TAG_MIN_TRACKS = 15
MOOD_PERCENT = 0.2


def parse_args():
    parser = argparse.ArgumentParser(description="Build fixed evaluation queries.")
    parser.add_argument(
        "--split", choices=["test", "validation"], default="test", help="Split to build."
    )
    parser.add_argument("--output", type=Path, default=None, help="Output JSON path.")
    return parser.parse_args()


def parse_tags(value):
    if pd.isna(value):
        return []
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    return parsed if isinstance(parsed, list) else []


def default_output(split):
    return QUERIES_PATH if split == "test" else EVAL_DIR / f"queries_{split}.json"


def main():
    args = parse_args()
    output = args.output or default_output(args.split)

    tracks = load_small_tracks()
    split_tracks = tracks[tracks[("set", "split")] == args.split]
    genres = sorted(tracks[("track", "genre_top")].dropna().unique())

    queries = []

    for genre_index, genre in enumerate(genres, start=1):
        relevant = sorted(
            int(track_id)
            for track_id in split_tracks.index[
                split_tracks[("track", "genre_top")] == genre
            ]
        )
        for phrasing, template in GENRE_PHRASINGS:
            queries.append(
                {
                    "id": f"genre_{genre_index:02d}_{phrasing}",
                    "type": "genre",
                    "query": template.format(genre=genre.lower()),
                    "genre": genre,
                    "phrasing": phrasing,
                    "relevant": relevant,
                }
            )

    tag_tracks = defaultdict(set)
    for track_id, value in split_tracks[("track", "tags")].items():
        for tag in parse_tags(value):
            tag_tracks[tag].add(int(track_id))

    selected_tags = [
        (tag, track_ids)
        for tag, track_ids in tag_tracks.items()
        if len(track_ids) >= TAG_MIN_TRACKS
    ]
    selected_tags.sort(key=lambda item: (-len(item[1]), item[0]))

    for tag_index, (tag, track_ids) in enumerate(selected_tags, start=1):
        queries.append(
            {
                "id": f"tag_{tag_index:02d}",
                "type": "tag",
                "query": tag,
                "tag": tag,
                "relevant": sorted(track_ids),
            }
        )

    echonest = pd.read_csv(ECHONEST_CSV, header=[0, 1, 2], index_col=0)
    echonest_split = echonest[echonest.index.isin(split_tracks.index)]

    for group, column, top, text in MOODS:
        values = echonest_split[("echonest", "audio_features", column)].dropna()
        if values.empty:
            continue
        count = max(1, round(len(values) * MOOD_PERCENT))
        if top:
            selected = values.sort_values(ascending=False, kind="mergesort").head(count)
        else:
            selected = values.sort_values(ascending=True, kind="mergesort").head(count)
        queries.append(
            {
                "id": f"mood_{group}",
                "type": "mood",
                "query": text,
                "mood": group,
                "relevant": sorted(int(track_id) for track_id in selected.index),
            }
        )

    payload = {
        "split": args.split,
        "num_tracks": len(split_tracks),
        "queries": queries,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    counts = defaultdict(int)
    for query in queries:
        counts[query["type"]] += 1
    print(f"Split: {args.split}")
    print(f"Tracks: {len(split_tracks)}")
    for query_type in ("genre", "tag", "mood"):
        print(f"{query_type.capitalize()} queries: {counts[query_type]}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
