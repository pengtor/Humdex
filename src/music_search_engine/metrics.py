"""Retrieval metrics shared by evaluation scripts."""

import numpy as np

PRECISION_K = 10
QUERY_TYPES = ["genre", "tag", "mood"]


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


def score_ranking(ranked_ids, relevant, universe, k=PRECISION_K):
    """Score one full ranking restricted to the requested split."""
    hits = [track_id in relevant for track_id in ranked_ids]
    return {
        "precision_at_10": float(precision_at_k(hits, k)),
        "average_precision": float(average_precision(hits)),
        "random_precision_at_10": float(len(relevant) / len(universe)),
        "random_average_precision": float(
            random_average_precision(len(universe), len(relevant))
        ),
    }


def evaluate_embeddings(
    audio_embeddings,
    track_ids,
    split_ids,
    queries,
    query_embeddings,
    k=PRECISION_K,
):
    """Score a validation split directly from embeddings (no FAISS needed).

    query_embeddings maps the exact query string to a text embedding. Only
    tracks from split_ids are ranked, matching scripts/evaluate.py.
    """
    split_ids = set(int(track_id) for track_id in split_ids)
    positions = [
        index
        for index, track_id in enumerate(track_ids)
        if int(track_id) in split_ids
    ]
    universe = {int(track_ids[index]) for index in positions}
    matrix = audio_embeddings[positions]

    rows = []
    for query in queries:
        relevant = {int(track_id) for track_id in query["relevant"]} & universe
        if not relevant:
            continue
        scores = matrix @ query_embeddings[query["query"]]
        order = np.argsort(-scores, kind="stable")
        ranked_ids = [int(track_ids[positions[i]]) for i in order]
        row = {
            "type": query["type"],
            "query": query["query"],
            **score_ranking(ranked_ids, relevant, universe, k),
        }
        rows.append(row)
    return rows
