from music_search_engine.config import INDEX_PATH
from music_search_engine.embeddings import load_embeddings
from music_search_engine.index import build_faiss_index, save_index


def main():
    embeddings, track_ids = load_embeddings()
    index = build_faiss_index(embeddings)
    save_index(index)

    print(f"Embeddings: {len(track_ids)}")
    print(f"Index: IndexFlatIP with {index.ntotal} vectors, dimension {index.d}")
    print(f"Saved {INDEX_PATH}")


if __name__ == "__main__":
    main()
