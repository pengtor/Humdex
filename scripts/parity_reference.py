"""Python reference embeddings and top-10 for the browser parity check."""

import argparse
import json
from pathlib import Path

import numpy as np

from music_search_engine.clap import embed_queries
from music_search_engine.engine import SearchEngine

SITE_DIR = Path("space_static")
TOP_K = 10


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--site-dir", type=Path, default=SITE_DIR)
    return parser.parse_args()


def main():
    args = parse_args()
    site = args.site_dir
    payload = json.loads((site / "results.json").read_text())
    manifest = json.loads((site / "model" / "manifest.json").read_text())
    dim = int(manifest.get("embedding_dim", 512))
    queries = [entry["query"] for entry in payload["queries"]]

    tracks = json.loads((site / "tracks.json").read_text())
    raw = np.fromfile(site / "embeddings.bin", dtype="<f2")
    vectors = raw.reshape(len(tracks), dim).astype(np.float32)

    engine = SearchEngine("best")
    query_embeddings = embed_queries(
        engine.model,
        engine.processor,
        queries,
        engine.device,
        engine.setup.prompt_mode,
    )

    scores = vectors @ query_embeddings.T
    top10 = []
    for q_index in range(len(queries)):
        order = np.argsort(-scores[:, q_index], kind="stable")[:TOP_K]
        top10.append([tracks[int(i)]["track_id"] for i in order])

    result = {
        "queries": queries,
        "embeddings": query_embeddings.astype(float).tolist(),
        "top10": top10,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
