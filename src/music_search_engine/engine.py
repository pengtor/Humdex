import pandas as pd

from .clap import embed_query, load_clap
from .data import audio_path, load_small_tracks
from .index import search_index
from .setups import get_setup, validate_setup


def _text(value, fallback="Unknown"):
    if pd.isna(value):
        return fallback
    text = str(value).strip()
    return text if text else fallback


class SearchEngine:
    def __init__(self, setup_name="best"):
        self.setup = get_setup(setup_name)
        self.index, self.track_ids = validate_setup(self.setup)
        self.model, self.processor, self.device = load_clap(self.setup.model)
        self.tracks = load_small_tracks()

    def search(self, query, k=10):
        embedding = embed_query(
            self.model,
            self.processor,
            query,
            self.device,
            self.setup.prompt_mode,
        )
        k = max(1, min(int(k), self.index.ntotal))
        scores, positions = search_index(self.index, embedding, k)

        results = []
        for rank, (score, position) in enumerate(zip(scores, positions), start=1):
            if position < 0:
                continue

            track_id = int(self.track_ids[position])
            results.append(
                {
                    "rank": rank,
                    "score": round(float(score), 4),
                    "track_id": f"{track_id:06d}",
                    "title": _text(self.tracks.loc[track_id, ("track", "title")]),
                    "artist": _text(self.tracks.loc[track_id, ("artist", "name")]),
                    "genre_top": _text(
                        self.tracks.loc[track_id, ("track", "genre_top")]
                    ),
                    "license": _text(
                        self.tracks.loc[track_id, ("track", "license")]
                    ),
                    "path": str(audio_path(track_id)),
                }
            )
        return results
