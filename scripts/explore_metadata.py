import ast
from collections import Counter
from pathlib import Path

import pandas as pd

METADATA_DIR = Path("data/raw/fma_metadata")

tracks = pd.read_csv(METADATA_DIR / "tracks.csv", header=[0, 1], index_col=0)
small = tracks[tracks[("set", "subset")] == "small"]

print(f"Small tracks: {len(small):,}\n")

genre_counts = small[("track", "genre_top")].value_counts()
print("Tracks per genre (track.genre_top):")
print(genre_counts.to_string())
print()

split_counts = small[("set", "split")].value_counts()
print("Tracks per split (set.split):")
print(split_counts.to_string())
print()


def parse_tags(value):
    if pd.isna(value):
        return []
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    return parsed if isinstance(parsed, list) else []


tag_counter = Counter()
tracks_with_tags = 0

for value in small[("track", "tags")]:
    tags = parse_tags(value)
    if tags:
        tracks_with_tags += 1
        tag_counter.update(tags)

tag_coverage = 100 * tracks_with_tags / len(small)
print(
    f"Tracks with at least one tag: {tracks_with_tags:,} / {len(small):,} "
    f"({tag_coverage:.2f}%)"
)
print("Top 20 tags:")
for tag, count in tag_counter.most_common(20):
    print(f"  {tag:<25} {count:>5}")
print()

echonest = pd.read_csv(METADATA_DIR / "echonest.csv", header=[0, 1, 2], index_col=0)

with_echonest = small.index.isin(echonest.index).sum()
echonest_coverage = 100 * with_echonest / len(small)
print(
    f"Small tracks present in echonest.csv: {with_echonest:,} / {len(small):,} "
    f"({echonest_coverage:.2f}%)"
)
