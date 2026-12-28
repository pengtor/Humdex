import faiss
import numpy as np

from .config import INDEX_PATH


def build_faiss_index(embeddings):
    vectors = np.array(embeddings, dtype=np.float32, copy=True)
    faiss.normalize_L2(vectors)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save_index(index, path=INDEX_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    faiss.write_index(index, str(temp))
    temp.replace(path)


def load_index(path=INDEX_PATH):
    if not path.exists():
        raise FileNotFoundError(
            f"No FAISS index found at {path}. Run scripts/build_index.py first."
        )
    return faiss.read_index(str(path))


def search_index(index, query, k):
    query = np.ascontiguousarray(query, dtype=np.float32)
    if query.ndim == 1:
        query = query[None, :]
    faiss.normalize_L2(query)

    scores, indices = index.search(query, k)
    return scores[0], indices[0]
