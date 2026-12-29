"""Consistent search setups: model, prompt mode, adapter and index together."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .config import (
    CORRECTED_MODEL_NAME,
    EMBEDDINGS_PATH,
    INDEX_PATH,
    MODEL_NAME,
    PROCESSED_DIR,
    TRACK_IDS_PATH,
)
from .index import load_index

ADAPTER_DIR = PROCESSED_DIR / "adapter"
ADAPTER_EMBEDDINGS_PATH = ADAPTER_DIR / "audio_embeddings.npy"
ADAPTER_TRACK_IDS_PATH = ADAPTER_DIR / "track_ids.npy"
ADAPTER_INDEX_PATH = ADAPTER_DIR / "faiss.index"
ADAPTER_STATE_PATH = ADAPTER_DIR / "adapter.pt"
ADAPTER_LOG_PATH = ADAPTER_DIR / "training_log.json"


@dataclass(frozen=True)
class Setup:
    name: str
    model: str
    prompt_mode: str
    index_path: Path
    track_ids_path: Path
    embeddings_path: Path
    adapter_path: Path | None = None
    metadata_path: Path | None = None


SETUPS = {
    "baseline": Setup(
        name="baseline",
        model=MODEL_NAME,
        prompt_mode="raw",
        index_path=INDEX_PATH,
        track_ids_path=TRACK_IDS_PATH,
        embeddings_path=EMBEDDINGS_PATH,
    ),
    "best": Setup(
        name="best",
        model=CORRECTED_MODEL_NAME,
        prompt_mode="ensemble",
        index_path=ADAPTER_INDEX_PATH,
        track_ids_path=ADAPTER_TRACK_IDS_PATH,
        embeddings_path=ADAPTER_EMBEDDINGS_PATH,
        adapter_path=ADAPTER_STATE_PATH,
        metadata_path=ADAPTER_LOG_PATH,
    ),
}


def get_setup(name):
    try:
        return SETUPS[name]
    except KeyError as exc:
        choices = ", ".join(sorted(SETUPS))
        raise SystemExit(f"Unknown setup '{name}'. Choose one of: {choices}.") from exc


def _require_file(path, setup_name, description, rebuild_hint):
    if not path.exists():
        raise SystemExit(
            f"Setup '{setup_name}' is incomplete: missing {description} at {path}. "
            f"{rebuild_hint}"
        )


def _validate_adapter(setup, index):
    assert setup.adapter_path is not None
    assert setup.metadata_path is not None

    _require_file(
        setup.metadata_path,
        setup.name,
        "adapter training metadata",
        "Retrain with scripts/train_adapter.py.",
    )
    metadata = json.loads(setup.metadata_path.read_text())
    logged_model = metadata.get("model")
    logged_prompt = metadata.get("prompt_mode")
    if logged_model != setup.model or logged_prompt != setup.prompt_mode:
        raise SystemExit(
            f"Setup '{setup.name}' mismatch: adapter metadata at "
            f"{setup.metadata_path} was trained with model '{logged_model}' and "
            f"prompt mode '{logged_prompt}', but the setup uses model "
            f"'{setup.model}' and prompt mode '{setup.prompt_mode}'. "
            "Use matching text encoder, adapter and index outputs."
        )

    _require_file(
        setup.adapter_path,
        setup.name,
        "adapter weights",
        "Retrain with scripts/train_adapter.py.",
    )
    state = torch.load(setup.adapter_path, map_location="cpu", weights_only=True)
    weight = state.get("linear.weight")
    bias = state.get("linear.bias")
    if (
        weight is None
        or bias is None
        or tuple(weight.shape) != (index.d, index.d)
        or tuple(bias.shape) != (index.d,)
    ):
        raise SystemExit(
            f"Setup '{setup.name}' mismatch: adapter weights at "
            f"{setup.adapter_path} do not match the {index.d}-dimensional "
            f"index at {setup.index_path}."
        )


def validate_setup(setup):
    """Load and cross-check all artifacts for a setup.

    Returns (index, track_ids) only after the text encoder metadata, adapter
    weights, audio embeddings, track ids and FAISS index all agree.
    """
    _require_file(
        setup.index_path,
        setup.name,
        "FAISS index",
        "Rebuild it with scripts/build_index.py or scripts/train_adapter.py.",
    )
    _require_file(
        setup.track_ids_path,
        setup.name,
        "track ids",
        "Rebuild them with scripts/embed_audio.py or scripts/train_adapter.py.",
    )
    _require_file(
        setup.embeddings_path,
        setup.name,
        "audio embeddings",
        "Rebuild them with scripts/embed_audio.py or scripts/train_adapter.py.",
    )

    index = load_index(setup.index_path)
    track_ids = np.load(setup.track_ids_path)
    embeddings = np.load(setup.embeddings_path).astype(np.float32)

    if index.ntotal != len(track_ids):
        raise SystemExit(
            f"Setup '{setup.name}' mismatch: index {setup.index_path} has "
            f"{index.ntotal} vectors but {setup.track_ids_path} has "
            f"{len(track_ids)} track ids."
        )
    if setup.track_ids_path != TRACK_IDS_PATH and TRACK_IDS_PATH.exists():
        canonical_ids = np.load(TRACK_IDS_PATH)
        if not np.array_equal(track_ids, canonical_ids):
            raise SystemExit(
                f"Setup '{setup.name}' mismatch: track ids in "
                f"{setup.track_ids_path} do not match the canonical order in "
                f"{TRACK_IDS_PATH}. Rebuild the setup from the same embeddings."
            )
    if embeddings.shape != (index.ntotal, index.d):
        raise SystemExit(
            f"Setup '{setup.name}' mismatch: embeddings {setup.embeddings_path} "
            f"have shape {embeddings.shape}, expected "
            f"({index.ntotal}, {index.d}) to match {setup.index_path}."
        )

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized = embeddings / np.maximum(norms, 1e-12)
    stored = index.reconstruct_n(0, index.ntotal)
    if not np.allclose(stored, normalized, atol=1e-4):
        raise SystemExit(
            f"Setup '{setup.name}' mismatch: index {setup.index_path} does not "
            f"contain the vectors from {setup.embeddings_path}. Rebuild the "
            "index from the same setup."
        )

    if setup.adapter_path is not None:
        _validate_adapter(setup, index)

    return index, track_ids
