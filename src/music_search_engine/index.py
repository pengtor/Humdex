import faiss
import numpy as np

from .config import INDEX_PATH


def build_faiss_index(embeddings):
    # IndexFlatIP on normalized vectors gives cosine similarity.
    vectors = np.array(embeddings, dtype=np.float32, copy=True)
    faiss.normalize_L2(vectors)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save_index(index):
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))


def load_index():
    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            f"No FAISS index found at {INDEX_PATH}. Run scripts/build_index.py first."
        )
    return faiss.read_index(str(INDEX_PATH))


def search_index(index, query, k):
    query = np.ascontiguousarray(query, dtype=np.float32)
    if query.ndim == 1:
        query = query[None, :]
    faiss.normalize_L2(query)

    scores, indices = index.search(query, k)
    return scores[0], indices[0]
