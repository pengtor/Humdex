import torch
import torch.nn.functional as F
from transformers import ClapModel, ClapProcessor

from .config import MODEL_NAME, SAMPLE_RATE


def load_clap():
    # Use CUDA automatically when it is available.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = ClapProcessor.from_pretrained(MODEL_NAME)
    model = ClapModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()
    return model, processor, device


def _pooler(output):
    # transformers 5 returns a model output with pooler_output.
    return output.pooler_output if hasattr(output, "pooler_output") else output


def embed_audio_batch(model, processor, clips, device):
    inputs = processor(audio=clips, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        output = model.get_audio_features(**inputs)

    features = F.normalize(_pooler(output), dim=-1)
    return features.cpu().numpy().astype("float32")


def embed_text(model, processor, text, device):
    inputs = processor(text=text, return_tensors="pt", padding=True)
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        output = model.get_text_features(**inputs)

    features = F.normalize(_pooler(output), dim=-1)
    return features.cpu().numpy().astype("float32")[0]
