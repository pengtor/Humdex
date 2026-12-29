import numpy as np
import torch
import torch.nn.functional as F
from transformers import ClapModel, ClapProcessor

from .config import MODEL_NAME, SAMPLE_RATE

# Prompt templates tried in experiment 1. The special "ensemble" mode averages
# the normalized text embeddings of all of these templates and re-normalizes.
PROMPT_TEMPLATES = {
    "raw": "{q}",
    "music": "{q} music",
    "sounds": "a song that sounds {q}",
    "this-track": "This is a {q} track.",
}
PROMPT_MODES = [*PROMPT_TEMPLATES, "ensemble"]


def load_clap(model_name=MODEL_NAME, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = ClapProcessor.from_pretrained(model_name)
    # Eager attention avoids PyTorch SDPA segfaults on ROCm/RDNA3. It gives
    # the same embeddings as SDPA within floating point noise.
    model = ClapModel.from_pretrained(
        model_name, attn_implementation="eager"
    ).to(device)
    model.eval()
    return model, processor, device


def _pooler(output):
    return output.pooler_output if hasattr(output, "pooler_output") else output


def _to_device(inputs, device, dtype=None):
    """Move model inputs to the device; cast float tensors for fp16 models."""
    moved = {}
    for key, value in inputs.items():
        if dtype is not None and value.is_floating_point():
            value = value.to(dtype)
        moved[key] = value.to(device)
    return moved


def embed_audio_batch(model, processor, clips, device):
    inputs = processor(audio=clips, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    inputs = _to_device(inputs, device, model.dtype)

    with torch.no_grad():
        output = model.get_audio_features(**inputs)

    features = F.normalize(_pooler(output), dim=-1)
    return features.cpu().numpy().astype("float32")


def embed_texts(model, processor, texts, device):
    """Embed a list of strings in one batch and L2-normalize each row."""
    inputs = processor(text=texts, return_tensors="pt", padding=True)
    inputs = _to_device(inputs, device, model.dtype)

    with torch.no_grad():
        output = model.get_text_features(**inputs)

    features = F.normalize(_pooler(output), dim=-1)
    return features.cpu().numpy().astype("float32")


def embed_text(model, processor, text, device):
    return embed_texts(model, processor, [text], device)[0]


def prompt_text(query, prompt_mode):
    if prompt_mode == "ensemble":
        raise ValueError("Use prompt_texts() for the ensemble prompt mode.")
    return PROMPT_TEMPLATES[prompt_mode].format(q=query)


def prompt_texts(query, prompt_mode):
    """Return the prompt strings for a query under the requested mode."""
    if prompt_mode == "ensemble":
        return [template.format(q=query) for template in PROMPT_TEMPLATES.values()]
    return [PROMPT_TEMPLATES[prompt_mode].format(q=query)]


def embed_queries(
    model,
    processor,
    queries,
    device,
    prompt_mode="raw",
    batch_size=64,
):
    """Embed many queries under one prompt mode, in batches.

    Ensemble mode embeds every template for every query, averages the
    normalized template embeddings and re-normalizes the average.
    """
    all_embeddings = []
    for offset in range(0, len(queries), batch_size):
        batch = queries[offset : offset + batch_size]
        if prompt_mode == "ensemble":
            prompts = [
                template.format(q=query)
                for query in batch
                for template in PROMPT_TEMPLATES.values()
            ]
            embeddings = embed_texts(model, processor, prompts, device)
            embeddings = embeddings.reshape(
                len(batch), len(PROMPT_TEMPLATES), embeddings.shape[-1]
            )
            embeddings = embeddings.mean(axis=1)
            norm = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / np.maximum(norm, 1e-12)
        else:
            prompts = [prompt_text(batch_query, prompt_mode) for batch_query in batch]
            embeddings = embed_texts(model, processor, prompts, device)
        all_embeddings.append(embeddings.astype("float32"))
    return np.concatenate(all_embeddings, axis=0)


def embed_query(model, processor, query, device, prompt_mode="raw"):
    """Embed one query, optionally averaging over all prompt templates."""
    return embed_queries(model, processor, [query], device, prompt_mode)[0]
