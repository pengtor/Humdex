import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from music_search_engine.clap import embed_text, load_clap
from music_search_engine.config import (
    EVAL_DIR,
    INDEX_PATH,
    MODEL_NAME,
    QUERIES_PATH,
    RESULTS_DIR,
)
from music_search_engine.data import load_small_tracks
from music_search_engine.embeddings import load_track_ids
from music_search_engine.index import load_index, search_index

QUERY_TYPES = ["genre", "tag", "mood"]
PHRASINGS = ["plain", "music", "song"]
PRECISION_K = 10


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate text-to-music search.")
    parser.add_argument(
        "--split", choices=["test", "validation"], default="test", help="Search split."
    )
    parser.add_argument("--run-name", default="baseline", help="Saved run name.")
    parser.add_argument("--queries", type=Path, default=None, help="Query JSON path.")
    return parser.parse_args()


def default_queries(split):
    return QUERIES_PATH if split == "test" else EVAL_DIR / f"queries_{split}.json"


def precision_at_k(hits, k):
    return sum(hits[:k]) / min(k, len(hits))


def average_precision(hits):
    relevant = sum(hits)
    if relevant == 0:
        return 0.0
    precision_sum = 0.0
    found = 0
    for rank, hit in enumerate(hits, start=1):
        if hit:
            found += 1
            precision_sum += found / rank
    return precision_sum / relevant


def random_average_precision(n, r):
    if r <= 0:
        return 0.0
    if n <= 1:
        return 1.0
    harmonic = sum(1.0 / k for k in range(1, n + 1))
    return harmonic / n + ((r - 1) / (n * (n - 1))) * (n - harmonic)


def aggregate(rows):
    if not rows:
        return {
            "num_queries": 0,
            "precision_at_10": 0.0,
            "random_precision_at_10": 0.0,
            "map": 0.0,
            "random_map": 0.0,
        }
    return {
        "num_queries": len(rows),
        "precision_at_10": float(np.mean([row["precision_at_10"] for row in rows])),
        "random_precision_at_10": float(
            np.mean([row["random_precision_at_10"] for row in rows])
        ),
        "map": float(np.mean([row["average_precision"] for row in rows])),
        "random_map": float(
            np.mean([row["random_average_precision"] for row in rows])
        ),
    }


def metrics_frame(rows):
    return pd.DataFrame(rows).to_string(
        index=False, float_format=lambda value: f"{value:.4f}"
    )


def main():
    args = parse_args()
    queries_path = args.queries or default_queries(args.split)
    if not queries_path.exists():
        raise SystemExit(
            f"Missing {queries_path}. Run scripts/make_queries.py --split {args.split}."
        )

    query_data = json.loads(queries_path.read_text())
    if query_data.get("split") != args.split:
        raise SystemExit(
            f"{queries_path} was built for split {query_data.get('split')}, not {args.split}."
        )
    queries = query_data["queries"]

    tracks = load_small_tracks()
    split_tracks = tracks[tracks[("set", "split")] == args.split]
    track_ids = load_track_ids()
    index = load_index()
    if index.ntotal != len(track_ids):
        raise SystemExit("Index size does not match track_ids.npy. Rebuild the index.")

    split_ids = {int(track_id) for track_id in split_tracks.index}
    universe = {int(track_id) for track_id in track_ids if int(track_id) in split_ids}
    genres = sorted(tracks[("track", "genre_top")].dropna().unique())
    genre_by_id = {
        int(track_id): genre
        for track_id, genre in tracks[("track", "genre_top")].items()
    }

    model, processor, device = load_clap()
    query_embeddings = {}
    per_query = []
    genre_confusion = {target: {returned: 0 for returned in genres} for target in genres}

    for query in queries:
        relevant = {int(track_id) for track_id in query["relevant"]} & universe
        if not relevant:
            print(f"Skipping {query['id']}: no indexed relevant tracks.")
            continue

        text = query["query"]
        if text not in query_embeddings:
            query_embeddings[text] = embed_text(model, processor, text, device)

        _, positions = search_index(index, query_embeddings[text], index.ntotal)
        ranked_ids = [
            int(track_ids[position])
            for position in positions
            if int(track_ids[position]) in universe
        ]
        hits = [track_id in relevant for track_id in ranked_ids]

        row = {key: value for key, value in query.items() if key != "relevant"}
        row.update(
            {
                "num_relevant": len(relevant),
                "precision_at_10": float(
                    precision_at_k(hits, PRECISION_K)
                ),
                "average_precision": float(average_precision(hits)),
                "random_precision_at_10": float(len(relevant) / len(universe)),
                "random_average_precision": float(
                    random_average_precision(len(universe), len(relevant))
                ),
            }
        )
        per_query.append(row)

        if query["type"] == "genre":
            target = query["genre"]
            for track_id in ranked_ids[:PRECISION_K]:
                returned = genre_by_id[track_id]
                genre_confusion[target][returned] += 1

    summary = {"all": aggregate(per_query)}
    for query_type in QUERY_TYPES:
        summary[query_type] = aggregate(
            [row for row in per_query if row["type"] == query_type]
        )

    per_genre = {
        genre: aggregate([row for row in per_query if row.get("genre") == genre])
        for genre in genres
    }
    phrasings = {
        phrasing: aggregate(
            [row for row in per_query if row.get("phrasing") == phrasing]
        )
        for phrasing in PHRASINGS
    }

    result = {
        "run_name": args.run_name,
        "model": MODEL_NAME,
        "settings": {
            "split": args.split,
            "queries_file": str(queries_path),
            "precision_k": PRECISION_K,
            "index": str(INDEX_PATH),
            "num_indexed_tracks": int(index.ntotal),
            "num_split_tracks": len(split_tracks),
            "num_searchable_split_tracks": len(universe),
            "embedding_dim": int(index.d),
            "device": str(device),
        },
        "summary": summary,
        "per_genre": per_genre,
        "phrasings": phrasings,
        "genre_confusion": genre_confusion,
        "per_query": per_query,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS_DIR / f"{args.run_name}.json"
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

    overall_rows = []
    for query_type in QUERY_TYPES:
        stats = summary[query_type]
        overall_rows.append(
            {
                "query_type": query_type,
                "queries": stats["num_queries"],
                "model P@10": stats["precision_at_10"],
                "random P@10": stats["random_precision_at_10"],
                "model mAP": stats["map"],
                "random mAP": stats["random_map"],
            }
        )
    stats = summary["all"]
    overall_rows.append(
        {
            "query_type": "all",
            "queries": stats["num_queries"],
            "model P@10": stats["precision_at_10"],
            "random P@10": stats["random_precision_at_10"],
            "model mAP": stats["map"],
            "random mAP": stats["random_map"],
        }
    )
    print("\nOverall metrics")
    print(metrics_frame(overall_rows))

    genre_rows = []
    for genre in genres:
        stats = per_genre[genre]
        genre_rows.append(
            {
                "genre": genre,
                "queries": stats["num_queries"],
                "model P@10": stats["precision_at_10"],
                "random P@10": stats["random_precision_at_10"],
                "model mAP": stats["map"],
                "random mAP": stats["random_map"],
            }
        )
    genre_rows.sort(key=lambda row: row["model P@10"], reverse=True)
    print("\nPrecision@10 by genre")
    print(metrics_frame(genre_rows))

    phrasing_rows = []
    for phrasing in PHRASINGS:
        stats = phrasings[phrasing]
        phrasing_rows.append(
            {
                "phrasing": phrasing,
                "queries": stats["num_queries"],
                "model P@10": stats["precision_at_10"],
                "random P@10": stats["random_precision_at_10"],
                "model mAP": stats["map"],
                "random mAP": stats["random_map"],
            }
        )
    print("\nGenre phrasing comparison")
    print(metrics_frame(phrasing_rows))

    ordered = sorted(per_query, key=lambda row: row["average_precision"], reverse=True)
    query_rows = [
        {
            "id": row["id"],
            "type": row["type"],
            "query": row["query"],
            "model P@10": row["precision_at_10"],
            "model AP": row["average_precision"],
            "random AP": row["random_average_precision"],
        }
        for row in ordered[:5]
    ]
    print("\nBest 5 queries by AP")
    print(metrics_frame(query_rows))

    query_rows = [
        {
            "id": row["id"],
            "type": row["type"],
            "query": row["query"],
            "model P@10": row["precision_at_10"],
            "model AP": row["average_precision"],
            "random AP": row["random_average_precision"],
        }
        for row in reversed(ordered[-5:])
    ]
    print("\nWorst 5 queries by AP")
    print(metrics_frame(query_rows))

    confusion = pd.DataFrame.from_dict(genre_confusion, orient="index")
    confusion = confusion.reindex(index=genres, columns=genres, fill_value=0).astype(int)
    confusion.index.name = "query genre"
    confusion.columns.name = "returned genre"
    print("\nGenre confusion (top-10 results across all phrasings; diagonal = correct)")
    print(confusion.to_string())

    print(f"\nSaved {result_path}")


if __name__ == "__main__":
    main()
