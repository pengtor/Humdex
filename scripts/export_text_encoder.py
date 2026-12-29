"""Export the CLAP text encoder for the browser static demo.

Exports ``openmirlab/larger_clap_music``'s text tower + text projection to
ONNX, plus an int8-quantized version and the tokenizer files transformers.js
needs. The runtime model shipped in ``space_static/model/onnx/`` is a hybrid
fp16 model with an int8 embedding table: pure int8 dynamic quantization drops
mean query-embedding cosine to ~0.95 (below the 0.99 parity target), while the
hybrid fp16/int8 model keeps cosine >0.999 and stays compact.
"""

import argparse
import json
import shutil
from pathlib import Path

import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.transformers.float16 import convert_float_to_float16
from transformers import AutoConfig, AutoTokenizer, ClapModel

from music_search_engine.config import CORRECTED_MODEL_NAME

DEFAULT_OUTPUT_DIR = Path("space_static/model")
DEFAULT_WORK_DIR = Path("data/processed/onnx_export")
OPSET = 17
TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
]


class ClapTextEncoder(nn.Module):
    """CLAP text tower + projection, returning L2-normalized 512-d vectors."""

    def __init__(self, model):
        super().__init__()
        self.text_model = model.text_model
        self.text_projection = model.text_projection

    def forward(self, input_ids, attention_mask):
        outputs = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        return F.normalize(self.text_projection(outputs.pooler_output), dim=-1)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export the Humdex CLAP text encoder to ONNX."
    )
    parser.add_argument("--model", default=CORRECTED_MODEL_NAME)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_WORK_DIR,
        help="Scratch directory for the fp32 and pure-int8 models (not uploaded).",
    )
    return parser.parse_args()


def export_fp32(model_name, path):
    model = ClapModel.from_pretrained(
        model_name, attn_implementation="eager"
    ).eval()
    wrapper = ClapTextEncoder(model).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    sample = tokenizer(["rock", "a song that sounds rock"], return_tensors="pt", padding=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (sample["input_ids"], sample["attention_mask"]),
            str(path),
            input_names=["input_ids", "attention_mask"],
            output_names=["text_embeds"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "attention_mask": {0: "batch", 1: "sequence"},
                "text_embeds": {0: "batch"},
            },
            opset_version=OPSET,
            dynamo=False,
        )
    return model, tokenizer


def build_hybrid_fp16(fp32_path, gather_path, output_path):
    """Quantize only the embedding Gather to int8, then convert the rest to fp16."""
    quantize_dynamic(
        fp32_path,
        gather_path,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["Gather"],
    )
    model = onnx.load(str(gather_path))
    model = convert_float_to_float16(
        model,
        keep_io_types=True,
        op_block_list=["Gather", "DequantizeLinear", "QuantizeLinear"],
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output_path))


def copy_tokenizer_files(model_name, tokenizer, model_dir):
    model_dir.mkdir(parents=True, exist_ok=True)
    AutoConfig.from_pretrained(model_name).save_pretrained(model_dir)

    from huggingface_hub import hf_hub_download

    for stale in ("vocab.json", "merges.txt", "special_tokens_map.json", "tokenizer.model"):
        (model_dir / stale).unlink(missing_ok=True)

    saved = {}
    for filename in TOKENIZER_FILES:
        try:
            try:
                source = hf_hub_download(model_name, filename, local_files_only=True)
            except Exception:
                source = hf_hub_download(model_name, filename)
            target = model_dir / filename
            shutil.copy2(source, target)
            saved[filename] = target.stat().st_size
        except Exception:
            continue
    if "tokenizer.json" not in saved:
        tokenizer.save_pretrained(model_dir)
        saved["tokenizer.json"] = (model_dir / "tokenizer.json").stat().st_size
    return saved


def main():
    args = parse_args()
    work_dir = args.work_dir
    model_dir = args.output_dir
    onnx_dir = model_dir / "onnx"
    work_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir.mkdir(parents=True, exist_ok=True)

    fp32_path = work_dir / "text_model.onnx"
    int8_path = work_dir / "text_model_int8.onnx"
    gather_path = work_dir / "text_model_gather_q8.onnx"
    hybrid_path = onnx_dir / "text_model_fp16.onnx"

    print(f"Exporting {args.model} text tower to {fp32_path}")
    _, tokenizer = export_fp32(args.model, fp32_path)

    print(f"Quantizing int8 model to {int8_path}")
    quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8)

    print(f"Building runtime fp16/int8 model to {hybrid_path}")
    build_hybrid_fp16(fp32_path, gather_path, hybrid_path)
    gather_path.unlink(missing_ok=True)

    tokenizer_sizes = copy_tokenizer_files(args.model, tokenizer, model_dir)

    fp32_bytes = fp32_path.stat().st_size
    int8_bytes = int8_path.stat().st_size
    hybrid_bytes = hybrid_path.stat().st_size
    tokenizer_bytes = sum(tokenizer_sizes.values())
    model_dir_bytes = sum(
        path.stat().st_size
        for path in model_dir.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    )

    manifest = {
        "model": args.model,
        "dtype": "fp16",
        "model_file": "onnx/text_model_fp16.onnx",
        "model_bytes": hybrid_bytes,
        "embedding_dim": 512,
        "opset": OPSET,
        "quantization": "fp16 weights + int8 quantized embedding table",
        "fp32_bytes": fp32_bytes,
        "int8_bytes": int8_bytes,
        "tokenizer_files": tokenizer_sizes,
    }
    (model_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    print("\nModel sizes")
    print(f"  fp32 ONNX:            {fp32_bytes / 1e6:6.1f} MB  ({fp32_path})")
    print(f"  int8 ONNX:            {int8_bytes / 1e6:6.1f} MB  ({int8_path})")
    print(f"  fp16+int8 embeddings: {hybrid_bytes / 1e6:6.1f} MB  ({hybrid_path})")
    print(f"  tokenizer files:      {tokenizer_bytes / 1e6:6.2f} MB")
    print(f"  space_static/model:   {model_dir_bytes / 1e6:6.1f} MB")
    print(
        "\nNote: pure int8 hurt query-embedding parity (mean cosine ~0.95), so the "
        "runtime\nmodel is hybrid fp16 with an int8 embedding table (cosine ~0.9999)."
    )


if __name__ == "__main__":
    main()
