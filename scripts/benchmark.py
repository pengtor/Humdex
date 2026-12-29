"""Benchmark Humdex inference configurations (CPU/GPU fp32/fp16, ONNX Runtime).

Measures separately:
  (a) MP3 decoding + resampling (DataLoader with workers)
  (b) model-only audio embedding throughput (precomputed log-mel inputs)
  (c) text query latency (p50/p95)
  (d) FAISS search latency (p50/p95)

Also checks that optimized configs still produce the same embeddings as fp32
(mean cosine similarity) and the same validation mAP, and saves one JSON file
per config to eval/benchmarks/<machine>_<config>.json.
"""

import argparse
import gc
import json
import os
import platform
import random
import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from music_search_engine.config import (
    CLIP_SECONDS,
    CORRECTED_MODEL_NAME,
    EVAL_DIR,
    SAMPLE_RATE,
    TRACKS_CSV,
)

# Set ROCm/RDNA3 workarounds before torch initializes HIP. config.py already
# sets TORCH_BLAS_PREFER_HIPBLASLT=0 when imported; making it explicit here
# keeps the script safe if import order changes.
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import ClapProcessor

from music_search_engine.clap import (
    PROMPT_MODES,
    PROMPT_TEMPLATES,
    _pooler,
    embed_queries,
    load_clap,
    prompt_text,
)
from music_search_engine.data import AUDIO_DIRS, load_middle_clip, load_tracks
from music_search_engine.index import load_index
from music_search_engine.metrics import aggregate, evaluate_embeddings

TORCH_CONFIGS = {
    "cpu_fp32": ("cpu", torch.float32),
    "gpu_fp32": ("cuda", torch.float32),
    "gpu_fp16": ("cuda", torch.float16),
}
ONNX_CONFIGS = ("onnx", "onnx_migraphx", "onnx_rocm")
DEFAULT_CONFIGS = ["cpu_fp32", "gpu_fp32", "gpu_fp16", "onnx"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=CORRECTED_MODEL_NAME,
        help="Hugging Face CLAP model id or local path.",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=DEFAULT_CONFIGS,
        choices=[*TORCH_CONFIGS, *ONNX_CONFIGS],
        help="Configurations to benchmark.",
    )
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument(
        "--queries",
        type=Path,
        default=None,
        help="Query JSON (default: eval/queries_<split>.json).",
    )
    parser.add_argument(
        "--prompt-mode",
        choices=PROMPT_MODES,
        default="ensemble",
        help="Text prompt mode used for query latency and validation mAP.",
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=Path("data/processed/chunks_larger_fixed/faiss_max.index"),
        help="FAISS index for the search latency measurement.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Use at most N split tracks (0 = all; default: full validation split).",
    )
    parser.add_argument(
        "--timing-limit",
        type=int,
        default=128,
        help="Tracks used for model-only throughput timing (0 = all decoded).",
    )
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=[8, 32, 64],
        help="Batch sizes for model-only throughput.",
    )
    parser.add_argument(
        "--pipeline-batch-size",
        type=int,
        default=32,
        help="Batch size for the end-to-end DataLoader + model pipeline.",
    )
    parser.add_argument(
        "--accuracy-batch-size",
        type=int,
        default=32,
        help="Batch size for the accuracy embedding pass.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="DataLoader worker processes for MP3 decoding.",
    )
    parser.add_argument("--warmup", type=int, default=2, help="Warm-up iterations.")
    parser.add_argument(
        "--query-repeats", type=int, default=30, help="Single-query timing repeats."
    )
    parser.add_argument(
        "--faiss-repeats", type=int, default=200, help="FAISS timing repeats."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=EVAL_DIR / "benchmarks",
        help="Directory for benchmark JSON files.",
    )
    parser.add_argument(
        "--machine",
        default=None,
        help="Machine name in the output filename (default: hostname).",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Seed for choosing --limit tracks."
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# DataLoader: MP3 decode + resample (48000 Hz mono, middle 10 s)
# ---------------------------------------------------------------------------


class ClipDataset(Dataset):
    """Decode one middle 10 s clip per track, padded/truncated to exactly 10 s."""

    def __init__(self, track_ids, subset="small"):
        self.track_ids = [int(track_id) for track_id in track_ids]
        self.subset = subset
        self.target_samples = int(CLIP_SECONDS * SAMPLE_RATE)

    def __len__(self):
        return len(self.track_ids)

    def __getitem__(self, index):
        track_id = self.track_ids[index]
        try:
            clip = load_middle_clip(track_id, self.subset)
        except Exception as exc:  # broken files should not crash workers
            return {
                "track_id": track_id,
                "audio": np.zeros(1, dtype=np.float32),
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

        clip = np.asarray(clip, dtype=np.float32)
        if len(clip) < self.target_samples:
            clip = np.pad(clip, (0, self.target_samples - len(clip)))
        else:
            clip = clip[: self.target_samples]
        return {
            "track_id": track_id,
            "audio": clip,
            "ok": True,
            "error": "",
        }


def collate_clips(batch):
    """Keep audio arrays as a list; clips all have the same length already."""
    return {
        "track_id": [item["track_id"] for item in batch],
        "audio": [item["audio"] for item in batch],
        "ok": [item["ok"] for item in batch],
        "error": [item["error"] for item in batch],
    }


def make_loader(track_ids, subset, batch_size, workers):
    dataset = ClipDataset(track_ids, subset)
    # spawn is safe after the GPU/HIP context exists in the parent process.
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=collate_clips,
        persistent_workers=workers > 0,
        prefetch_factor=2 if workers > 0 else None,
        multiprocessing_context="spawn" if workers > 0 else None,
    )


def decode_tracks(track_ids, subset, workers):
    """Time MP3 decoding + resampling over all tracks and keep decoded clips."""
    loader = make_loader(track_ids, subset, batch_size=32, workers=workers)

    # Warm-up: start worker processes (spawn) and warm the page cache.
    warmup_iterator = iter(loader)
    next(warmup_iterator)
    del warmup_iterator

    start = time.perf_counter()
    decoded_ids, clips, errors = [], [], []
    for batch in loader:
        for track_id, audio, ok, error in zip(
            batch["track_id"], batch["audio"], batch["ok"], batch["error"]
        ):
            if ok:
                decoded_ids.append(track_id)
                clips.append(audio)
            else:
                errors.append({"track_id": track_id, "error": error})
    elapsed = time.perf_counter() - start
    return decoded_ids, clips, errors, elapsed


def time_pipeline(
    track_ids, subset, workers, batch_size, process_batch, device
):
    """End-to-end DataLoader -> processor -> model throughput."""
    loader = make_loader(track_ids, subset, batch_size, workers)

    # Start persistent workers before the timer so spawn overhead is excluded.
    warmup_iterator = iter(loader)
    next(warmup_iterator)
    del warmup_iterator

    sync_device(device)
    start = time.perf_counter()
    count = 0
    for batch in loader:
        clips = [audio for audio, ok in zip(batch["audio"], batch["ok"]) if ok]
        if not clips:
            continue
        process_batch(clips)
        count += len(clips)
    sync_device(device)
    elapsed = time.perf_counter() - start
    return {
        "batch_size": batch_size,
        "tracks": count,
        "workers": workers,
        "seconds": round(elapsed, 3),
        "tracks_per_sec": round(count / elapsed, 2) if elapsed > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def sync_device(device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def percentile_latency(times_ms):
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(arr.mean()), 3),
        "repeats": int(len(arr)),
    }


def cpu_name():
    try:
        text = Path("/proc/cpuinfo").read_text()
        for line in text.splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "CPU"


def device_info(device, dtype, gpu_peak_gib=None, gpu_allocated_gib=None):
    info = {
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "torch_version": torch.__version__,
    }
    if str(device).startswith("cuda") and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        info.update(
            {
                "gpu_name": torch.cuda.get_device_name(0),
                "gfx": getattr(props, "gcnArchName", "unknown"),
                "hip_version": torch.version.hip,
                "gpu_memory_total_gib": round(total / 1024**3, 2),
                "gpu_memory_free_gib": round(free / 1024**3, 2),
                "gpu_memory_allocated_gib": (
                    None
                    if gpu_allocated_gib is None
                    else round(float(gpu_allocated_gib), 3)
                ),
                "gpu_memory_peak_gib": (
                    None if gpu_peak_gib is None else round(float(gpu_peak_gib), 3)
                ),
            }
        )
    else:
        info["cpu_name"] = cpu_name()
    return info


def machine_name(cli_value):
    raw = cli_value or platform.node() or "machine"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("_") or "machine"


def precompute_features(processor, clips, batch_size=32):
    """Run the CLAP feature extractor once; reused for model-only timing."""
    parts = []
    for offset in range(0, len(clips), batch_size):
        chunks = clips[offset : offset + batch_size]
        inputs = processor(audio=chunks, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        parts.append(inputs["input_features"].float().cpu())
    return torch.cat(parts, dim=0)


def embed_queries_with_text_fn(texts_fn, queries, prompt_mode, batch_size=64):
    """Same prompt logic as clap.embed_queries, but with a custom text encoder."""
    all_embeddings = []
    for offset in range(0, len(queries), batch_size):
        batch = queries[offset : offset + batch_size]
        if prompt_mode == "ensemble":
            prompts = [
                template.format(q=query)
                for query in batch
                for template in PROMPT_TEMPLATES.values()
            ]
            embeddings = texts_fn(prompts)
            embeddings = embeddings.reshape(
                len(batch), len(PROMPT_TEMPLATES), embeddings.shape[-1]
            )
            embeddings = embeddings.mean(axis=1)
            norm = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / np.maximum(norm, 1e-12)
        else:
            prompts = [prompt_text(query, prompt_mode) for query in batch]
            embeddings = texts_fn(prompts)
        all_embeddings.append(embeddings.astype("float32"))
    return np.concatenate(all_embeddings, axis=0)


def measure_faiss_latency(index_path, k=10, repeats=200):
    try:
        index = load_index(index_path)
    except Exception as exc:
        return {"status": "unavailable", "reason": str(exc)}
    rng = np.random.default_rng(0)
    query = rng.standard_normal((1, index.d)).astype(np.float32)
    query /= max(float(np.linalg.norm(query)), 1e-12)
    for _ in range(10):
        index.search(query, k)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        index.search(query, k)
        times.append((time.perf_counter() - start) * 1000.0)
    lat = percentile_latency(times)
    lat.update(
        {
            "status": "ok",
            "index": str(index_path),
            "ntotal": int(index.ntotal),
            "dim": int(index.d),
            "k": k,
        }
    )
    return lat


def load_queries(args):
    path = args.queries or (
        EVAL_DIR / f"queries_{args.split}.json"
        if args.split != "test"
        else EVAL_DIR / "queries.json"
    )
    if not path.exists():
        raise SystemExit(f"Missing queries file: {path}")
    payload = json.loads(path.read_text())
    if payload.get("split") != args.split:
        raise SystemExit(f"{path} is for split {payload.get('split')}, not {args.split}.")
    return payload["queries"]


def select_track_ids(args):
    tracks = load_tracks("small")
    split_tracks = tracks[tracks[("set", "split")] == args.split]
    ids = sorted(int(track_id) for track_id in split_tracks.index)
    if args.limit and args.limit < len(ids):
        rng = random.Random(args.seed)
        ids = sorted(rng.sample(ids, args.limit))
    return ids


def compare_embeddings(reference, reference_ids, candidate, candidate_ids):
    ref_by_id = {
        int(track_id): i for i, track_id in enumerate(reference_ids)
    }
    cosines = []
    for row, track_id in enumerate(candidate_ids):
        ref_row = ref_by_id.get(int(track_id))
        if ref_row is None:
            continue
        a = reference[ref_row].astype(np.float64)
        b = candidate[row].astype(np.float64)
        denom = max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12)
        cosines.append(float(np.dot(a, b) / denom))
    return float(np.mean(cosines)) if cosines else None, len(cosines)


def score_validation(audio_embeddings, track_ids, queries, query_embeddings, prompt_mode):
    unique_queries = sorted({query["query"] for query in queries})
    query_by_text = {
        text: query_embeddings[i] for i, text in enumerate(unique_queries)
    }
    rows = evaluate_embeddings(
        audio_embeddings,
        np.asarray(track_ids, dtype=np.int64),
        set(int(track_id) for track_id in track_ids),
        queries,
        query_by_text,
    )
    stats = aggregate(rows)
    return {
        "validation_map": round(stats["map"], 6),
        "validation_precision_at_10": round(stats["precision_at_10"], 6),
        "num_queries": int(stats["num_queries"]),
        "prompt_mode": prompt_mode,
    }


def write_result(output_dir, machine, config_name, payload):
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{machine}_{config_name}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(f"Saved {path}")
    return path


def base_payload(args, machine, config_name, decode_info, faiss_info, extra=None):
    payload = {
        "machine": machine,
        "config": config_name,
        "status": "ok",
        "model": args.model,
        "prompt_mode": args.prompt_mode,
        "split": args.split,
        "decode": decode_info,
        "faiss_latency": faiss_info,
        "notes": [],
    }
    if extra:
        payload.update(extra)
    return payload


# ---------------------------------------------------------------------------
# PyTorch config (CPU fp32, GPU fp32, GPU fp16)
# ---------------------------------------------------------------------------


def embed_features_torch(model, features, batch_size, device, dtype):
    outputs = []
    for offset in range(0, len(features), batch_size):
        batch = features[offset : offset + batch_size].to(device=device, dtype=dtype)
        with torch.no_grad():
            output = model.get_audio_features(input_features=batch)
        embeddings = F.normalize(_pooler(output), dim=-1)
        outputs.append(embeddings.float().cpu().numpy())
    if not outputs:
        return np.empty((0, 0), dtype=np.float32)
    return np.concatenate(outputs, axis=0).astype(np.float32)


def run_torch_config(name, args, data, processor, queries, common, state):
    device, dtype = TORCH_CONFIGS[name]
    payload = base_payload(
        args,
        args.machine,
        name,
        common["decode"],
        common["faiss"],
        extra={
            "device": device_info(device, dtype),
            "tracks": {
                "decoded": len(data["track_ids"]),
                "timing": int(data["timing_n"]),
            },
            "batch_sizes": args.batch_sizes,
            "model_only": [],
            "query_latency_ms": {},
            "accuracy": {},
        },
    )

    if device == "cuda" and not torch.cuda.is_available():
        payload["status"] = "unavailable"
        payload["reason"] = (
            "torch.cuda.is_available() is False; no ROCm/HIP GPU visible."
        )
        write_result(args.output_dir, args.machine, name, payload)
        return None

    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    print(f"\n=== {name}: {device} {str(dtype).replace('torch.', '')} ===")
    model, _, _ = load_clap(args.model, device=device)
    if dtype != torch.float32:
        model = model.to(dtype=dtype)
    model.eval()
    if device == "cuda":
        free, total = torch.cuda.mem_get_info(0)
        print(
            f"  GPU: {torch.cuda.get_device_name(0)} | "
            f"HIP {torch.version.hip} | "
            f"{total / 1024**3:.1f} GiB total, {free / 1024**3:.1f} GiB free"
        )

    features = data["features"]
    timing_features = features[: data["timing_n"]]

    # (b) Model-only audio embedding throughput, with warm-up before timing.
    for batch_size in args.batch_sizes:
        warm = timing_features[: min(batch_size, len(timing_features))]
        for _ in range(max(1, args.warmup)):
            embed_features_torch(model, warm, min(batch_size, len(warm)), device, dtype)
        sync_device(device)
        start = time.perf_counter()
        embed_features_torch(model, timing_features, batch_size, device, dtype)
        sync_device(device)
        elapsed = time.perf_counter() - start
        result = {
            "batch_size": int(batch_size),
            "tracks": int(len(timing_features)),
            "seconds": round(elapsed, 3),
            "tracks_per_sec": round(len(timing_features) / elapsed, 2)
            if elapsed > 0
            else 0.0,
        }
        payload["model_only"].append(result)
        print(
            f"  model-only bs={batch_size}: "
            f"{result['tracks_per_sec']:.2f} tracks/s"
        )

    # End-to-end pipeline with DataLoader workers decoding MP3s.
    def process_batch(clips):
        inputs = processor(
            audio=clips, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        )
        batch = inputs["input_features"].to(device=device, dtype=dtype)
        with torch.no_grad():
            output = model.get_audio_features(input_features=batch)
        F.normalize(_pooler(output), dim=-1).float().cpu().numpy()

    timing_ids = data["track_ids"][: data["timing_n"]]
    payload["pipeline"] = time_pipeline(
        timing_ids,
        args.subset,
        args.workers,
        args.pipeline_batch_size,
        process_batch,
        device,
    )
    print(
        f"  pipeline bs={args.pipeline_batch_size}: "
        f"{payload['pipeline']['tracks_per_sec']:.2f} tracks/s"
    )

    # (c) Single text query latency.
    query_text = queries[0]["query"]
    for _ in range(max(1, args.warmup)):
        embed_queries(model, processor, [query_text], device, args.prompt_mode)
        sync_device(device)
    query_times = []
    for _ in range(args.query_repeats):
        sync_device(device)
        start = time.perf_counter()
        embed_queries(model, processor, [query_text], device, args.prompt_mode)
        sync_device(device)
        query_times.append((time.perf_counter() - start) * 1000.0)
    payload["query_latency_ms"] = percentile_latency(query_times)
    payload["query_latency_ms"]["prompt_mode"] = args.prompt_mode
    print(
        f"  query latency p50={payload['query_latency_ms']['p50_ms']:.2f} ms "
        f"p95={payload['query_latency_ms']['p95_ms']:.2f} ms"
    )

    # Accuracy: full embedding pass over decoded validation tracks + mAP.
    audio_embeddings = embed_features_torch(
        model, features, args.accuracy_batch_size, device, dtype
    )
    unique_queries = sorted({query["query"] for query in queries})
    query_matrix = embed_queries(
        model, processor, unique_queries, device, args.prompt_mode
    )
    score = score_validation(
        audio_embeddings,
        data["track_ids"],
        queries,
        query_matrix,
        args.prompt_mode,
    )
    peak_gib = allocated_gib = None
    if device == "cuda":
        peak_gib = torch.cuda.max_memory_allocated() / 1024**3
        allocated_gib = torch.cuda.memory_allocated() / 1024**3
    payload["device"] = device_info(device, dtype, peak_gib, allocated_gib)

    # Bottleneck: compare decoding (a) with the best model-only rate (b).
    best_model_tps = max(
        (item["tracks_per_sec"] for item in payload["model_only"]), default=0.0
    )
    decode_tps = common["decode"]["tracks_per_sec"]
    payload["bottleneck"] = "decode" if decode_tps < best_model_tps else "model"
    payload["bottleneck_detail"] = {
        "decode_tracks_per_sec": decode_tps,
        "best_model_only_tracks_per_sec": best_model_tps,
        "pipeline_tracks_per_sec": payload["pipeline"]["tracks_per_sec"],
    }
    payload["accuracy"] = score
    payload["accuracy"]["embeddings"] = audio_embeddings
    payload["accuracy"]["embedding_track_ids"] = data["track_ids"]

    # Compare to the fp32 reference while model is still alive. Main fills in
    # the delta once all configs are done; store raw arrays in state instead of
    # JSON.
    state["results"][name] = payload
    state["embeddings"][name] = (data["track_ids"], audio_embeddings)
    state["maps"][name] = score["validation_map"]

    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return payload


# ---------------------------------------------------------------------------
# ONNX Runtime config (MIGraphX / ROCm execution provider, or unavailable)
# ---------------------------------------------------------------------------


class ClapAudioEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_features):
        return _pooler(self.model.get_audio_features(input_features=input_features))


class ClapTextEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return _pooler(
            self.model.get_text_features(
                input_ids=input_ids, attention_mask=attention_mask
            )
        )


def embed_features_onnx(session, features, batch_size):
    array = (
        features.detach().cpu().numpy()
        if torch.is_tensor(features)
        else np.asarray(features)
    )
    input_name = session.get_inputs()[0].name
    outputs = []
    for offset in range(0, len(array), batch_size):
        batch = np.ascontiguousarray(
            array[offset : offset + batch_size], dtype=np.float32
        )
        out = session.run(None, {input_name: batch})[0].astype(np.float32)
        norm = np.linalg.norm(out, axis=1, keepdims=True)
        outputs.append(out / np.maximum(norm, 1e-12))
    return np.concatenate(outputs, axis=0) if outputs else np.empty((0, 0), np.float32)


def make_onnx_text_fn(session):
    input_names = {item.name for item in session.get_inputs()}

    def embed_texts_onnx(processor, texts):
        inputs = processor(text=texts, return_tensors="pt", padding=True)
        feed = {
            name: inputs[name].detach().cpu().numpy()
            for name in input_names
            if name in inputs
        }
        out = session.run(None, feed)[0].astype(np.float32)
        norm = np.linalg.norm(out, axis=1, keepdims=True)
        return (out / np.maximum(norm, 1e-12)).astype(np.float32)

    return embed_texts_onnx


def export_onnx_models(model, processor, features, tmp_dir):
    """Export CLAP audio and text towers to ONNX (fp32, dynamic batch)."""
    tmp_dir = Path(tmp_dir)
    audio_path = tmp_dir / "clap_audio.onnx"
    text_path = tmp_dir / "clap_text.onnx"

    audio_wrapper = ClapAudioEncoder(model).eval()
    dummy_audio = features[: min(2, len(features))].float()
    export_kwargs = dict(
        input_names=["input_features"],
        output_names=["embeddings"],
        dynamic_axes={
            "input_features": {0: "batch"},
            "embeddings": {0: "batch"},
        },
        opset_version=17,
    )
    try:
        torch.onnx.export(
            audio_wrapper, (dummy_audio,), str(audio_path), dynamo=False, **export_kwargs
        )
    except TypeError:
        # Older torch versions do not accept dynamo=.
        torch.onnx.export(
            audio_wrapper, (dummy_audio,), str(audio_path), **export_kwargs
        )

    text_inputs = processor(text=["test query"], return_tensors="pt", padding=True)
    dummy_ids = text_inputs["input_ids"]
    dummy_mask = text_inputs.get(
        "attention_mask", torch.ones_like(dummy_ids)
    )
    text_wrapper = ClapTextEncoder(model).eval()
    text_kwargs = dict(
        input_names=["input_ids", "attention_mask"],
        output_names=["embeddings"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            "embeddings": {0: "batch"},
        },
        opset_version=17,
    )
    try:
        torch.onnx.export(
            text_wrapper,
            (dummy_ids, dummy_mask),
            str(text_path),
            dynamo=False,
            **text_kwargs,
        )
    except TypeError:
        torch.onnx.export(
            text_wrapper, (dummy_ids, dummy_mask), str(text_path), **text_kwargs
        )
    return audio_path, text_path


def run_onnx_config(name, args, data, processor, queries, common, state):
    payload = base_payload(
        args,
        args.machine,
        name,
        common["decode"],
        common["faiss"],
        extra={
            "tracks": {
                "decoded": len(data["track_ids"]),
                "timing": int(data["timing_n"]),
            },
            "batch_sizes": args.batch_sizes,
            "model_only": [],
            "query_latency_ms": {},
            "accuracy": {},
        },
    )

    try:
        import onnxruntime as ort
    except ImportError as exc:
        payload["status"] = "unavailable"
        payload["reason"] = f"onnxruntime is not installed: {exc}"
        write_result(args.output_dir, args.machine, name, payload)
        return None

    available = ort.get_available_providers()
    desired = {
        "onnx": ["MIGraphXExecutionProvider", "ROCmExecutionProvider"],
        "onnx_migraphx": ["MIGraphXExecutionProvider"],
        "onnx_rocm": ["ROCmExecutionProvider"],
    }[name]
    usable = [ep for ep in desired if ep in available]
    if not usable:
        # Record the limitation instead of silently falling back to CPU.
        payload["status"] = "unavailable"
        payload["reason"] = (
            f"onnxruntime {ort.__version__} has providers {available}; "
            f"no ROCm or MIGraphX execution provider for RDNA3/gfx1100. "
            "Install onnxruntime-rocm (or a MIGraphX-enabled build) to run this config."
        )
        payload["notes"].append("Not benchmarked; ONNX Runtime ROCm/MIGraphX EP unavailable.")
        write_result(args.output_dir, args.machine, name, payload)
        return None

    execution_provider = usable[0]
    print(f"\n=== {name}: onnxruntime {ort.__version__} EP={execution_provider} ===")

    # Export with PyTorch on CPU fp32, then release that model before timing.
    print("  exporting audio and text encoders to ONNX ...")
    try:
        torch_model, _, _ = load_clap(args.model, device="cpu")
        tmp_dir = tempfile.mkdtemp(prefix="humdex_onnx_")
        audio_path, text_path = export_onnx_models(
            torch_model, processor, data["features"], tmp_dir
        )
        del torch_model
        gc.collect()
    except Exception as exc:
        payload["status"] = "error"
        payload["reason"] = f"ONNX export failed: {type(exc).__name__}: {exc}"
        write_result(args.output_dir, args.machine, name, payload)
        return None

    try:
        audio_session = ort.InferenceSession(str(audio_path), providers=[execution_provider])
        text_session = ort.InferenceSession(str(text_path), providers=[execution_provider])
    except Exception as exc:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        payload["status"] = "error"
        payload["reason"] = (
            f"ONNX Runtime session creation failed with {execution_provider}: "
            f"{type(exc).__name__}: {exc}"
        )
        write_result(args.output_dir, args.machine, name, payload)
        return None
    shutil.rmtree(tmp_dir, ignore_errors=True)

    device = "cuda" if "ROCm" in execution_provider or "MIGraphX" in execution_provider else "cpu"
    payload["device"] = device_info(device, torch.float32)
    payload["device"]["execution_provider"] = execution_provider
    payload["device"]["onnxruntime_version"] = ort.__version__

    features = data["features"]
    timing_features = features[: data["timing_n"]]
    text_fn = make_onnx_text_fn(text_session)

    # (b) Model-only throughput.
    for batch_size in args.batch_sizes:
        warm = timing_features[: min(batch_size, len(timing_features))]
        for _ in range(max(1, args.warmup)):
            embed_features_onnx(audio_session, warm, min(batch_size, len(warm)))
        start = time.perf_counter()
        embed_features_onnx(audio_session, timing_features, batch_size)
        elapsed = time.perf_counter() - start
        result = {
            "batch_size": int(batch_size),
            "tracks": int(len(timing_features)),
            "seconds": round(elapsed, 3),
            "tracks_per_sec": round(len(timing_features) / elapsed, 2)
            if elapsed > 0
            else 0.0,
        }
        payload["model_only"].append(result)
        print(f"  model-only bs={batch_size}: {result['tracks_per_sec']:.2f} tracks/s")

    def process_batch(clips):
        inputs = processor(audio=clips, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        feats = inputs["input_features"].detach().cpu().numpy().astype(np.float32)
        audio_session.run(None, {audio_session.get_inputs()[0].name: feats})

    timing_ids = data["track_ids"][: data["timing_n"]]
    payload["pipeline"] = time_pipeline(
        timing_ids,
        args.subset,
        args.workers,
        args.pipeline_batch_size,
        process_batch,
        device,
    )
    print(
        f"  pipeline bs={args.pipeline_batch_size}: "
        f"{payload['pipeline']['tracks_per_sec']:.2f} tracks/s"
    )

    # (c) Single text query latency.
    query_text = queries[0]["query"]

    def query_embedding(text):
        return embed_queries_with_text_fn(
            lambda prompts: text_fn(processor, prompts),
            [text],
            args.prompt_mode,
        )

    for _ in range(max(1, args.warmup)):
        query_embedding(query_text)
    query_times = []
    for _ in range(args.query_repeats):
        start = time.perf_counter()
        query_embedding(query_text)
        query_times.append((time.perf_counter() - start) * 1000.0)
    payload["query_latency_ms"] = percentile_latency(query_times)
    payload["query_latency_ms"]["prompt_mode"] = args.prompt_mode
    print(
        f"  query latency p50={payload['query_latency_ms']['p50_ms']:.2f} ms "
        f"p95={payload['query_latency_ms']['p95_ms']:.2f} ms"
    )

    audio_embeddings = embed_features_onnx(
        audio_session, features, args.accuracy_batch_size
    )
    unique_queries = sorted({query["query"] for query in queries})
    query_matrix = embed_queries_with_text_fn(
        lambda prompts: text_fn(processor, prompts),
        unique_queries,
        args.prompt_mode,
    )
    score = score_validation(
        audio_embeddings,
        data["track_ids"],
        queries,
        query_matrix,
        args.prompt_mode,
    )
    payload["accuracy"] = score
    payload["accuracy"]["embeddings"] = audio_embeddings
    payload["accuracy"]["embedding_track_ids"] = data["track_ids"]

    best_model_tps = max(
        (item["tracks_per_sec"] for item in payload["model_only"]), default=0.0
    )
    decode_tps = common["decode"]["tracks_per_sec"]
    payload["bottleneck"] = "decode" if decode_tps < best_model_tps else "model"
    payload["bottleneck_detail"] = {
        "decode_tracks_per_sec": decode_tps,
        "best_model_only_tracks_per_sec": best_model_tps,
        "pipeline_tracks_per_sec": payload["pipeline"]["tracks_per_sec"],
    }

    state["results"][name] = payload
    state["embeddings"][name] = (data["track_ids"], audio_embeddings)
    state["maps"][name] = score["validation_map"]
    return payload


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    args = parse_args()
    if args.machine is None:
        args.machine = machine_name(None)

    queries = load_queries(args)
    if not TRACKS_CSV.exists():
        raise SystemExit(
            f"Missing FMA metadata: {TRACKS_CSV} is not readable. "
            "data/raw should contain fma_metadata/ (tracks.csv) and fma_small/. "
            "Restore or download FMA small before running the benchmark."
        )
    audio_dir = AUDIO_DIRS["small"]
    if not audio_dir.is_dir():
        raise SystemExit(
            f"Missing FMA audio directory: {audio_dir}. "
            "Mount the FMA small audio at data/raw/fma_small before benchmarking."
        )
    track_ids = select_track_ids(args)
    print(f"Machine: {args.machine}")
    print(f"Tracks: {len(track_ids)} ({args.split} split), model: {args.model}")

    # (a) Decode all MP3s once with multi-worker DataLoader; keep clips for
    # feature precomputation and accuracy.
    print("Decoding MP3s with DataLoader ...")
    decoded_ids, clips, decode_errors, decode_seconds = decode_tracks(
        track_ids, "small", args.workers
    )
    if not decoded_ids:
        raise SystemExit(
            f"No audio files decoded from {audio_dir}. "
            "Check that data/raw points at the FMA dataset (fma_small + fma_metadata)."
        )
    decode_info = {
        "tracks": len(decoded_ids),
        "seconds": round(decode_seconds, 3),
        "tracks_per_sec": round(len(decoded_ids) / decode_seconds, 2)
        if decode_seconds > 0
        else 0.0,
        "workers": args.workers,
        "failed": len(decode_errors),
    }
    if decode_errors:
        decode_info["errors_sample"] = decode_errors[:5]
    print(
        f"Decoded {len(decoded_ids)} tracks in {decode_seconds:.1f}s "
        f"({decode_info['tracks_per_sec']:.2f} tracks/s)"
    )

    # Load the processor once and compute log-mel features once. This makes
    # model-only timing purely the forward pass (no decode, no preprocess).
    processor = ClapProcessor.from_pretrained(args.model)
    print("Precomputing log-mel features ...")
    features = precompute_features(processor, clips, batch_size=32)
    if args.timing_limit and args.timing_limit < len(decoded_ids):
        timing_n = args.timing_limit
    else:
        timing_n = len(decoded_ids)
    data = {
        "track_ids": decoded_ids,
        "clips": clips,
        "features": features,
        "timing_n": timing_n,
    }
    common = {
        "decode": decode_info,
        "faiss": measure_faiss_latency(args.index, repeats=args.faiss_repeats),
    }
    print(
        "FAISS latency: "
        + (
            f"p50={common['faiss']['p50_ms']:.3f} ms"
            if common["faiss"].get("status") == "ok"
            else f"unavailable ({common['faiss'].get('reason')})"
        )
    )

    # Make sure an fp32 reference runs first for the accuracy comparison.
    requested = list(dict.fromkeys(args.configs))
    canonical = ["cpu_fp32", "gpu_fp32", "gpu_fp16", "onnx", "onnx_migraphx", "onnx_rocm"]
    ordered = [name for name in canonical if name in requested]
    if "cpu_fp32" in ordered:
        reference_name = "cpu_fp32"
    elif "gpu_fp32" in ordered:
        reference_name = "gpu_fp32"
    else:
        print("Adding cpu_fp32 as the fp32 accuracy reference.")
        ordered.insert(0, "cpu_fp32")
        reference_name = "cpu_fp32"

    state = {"results": {}, "embeddings": {}, "maps": {}}
    args.subset = "small"

    for name in ordered:
        try:
            if name in TORCH_CONFIGS:
                run_torch_config(name, args, data, processor, queries, common, state)
            else:
                run_onnx_config(name, args, data, processor, queries, common, state)
        except Exception as exc:
            payload = base_payload(
                args, args.machine, name, common["decode"], common["faiss"]
            )
            payload["status"] = "error"
            payload["reason"] = f"{type(exc).__name__}: {exc}"
            write_result(args.output_dir, args.machine, name, payload)
            print(f"{name} failed: {payload['reason']}")

    if reference_name in state["maps"]:
        ref_ids, ref_emb = state["embeddings"][reference_name]
        ref_map = state["maps"][reference_name]
    else:
        print("No fp32 reference ran; skipping accuracy comparison.")
        ref_ids = ref_emb = ref_map = None

    for name, payload in state["results"].items():
        accuracy = payload["accuracy"]
        if ref_emb is not None:
            ids, emb = state["embeddings"][name]
            mean_cos, compared = compare_embeddings(ref_emb, ref_ids, emb, ids)
            accuracy["reference_config"] = reference_name
            accuracy["compared_tracks"] = compared
            accuracy["mean_cosine_to_fp32"] = (
                None if mean_cos is None else round(mean_cos, 6)
            )
            accuracy["map_change"] = round(
                accuracy["validation_map"] - ref_map, 6
            )
        # Raw arrays are only in memory; remove before writing JSON.
        accuracy.pop("embeddings", None)
        accuracy.pop("embedding_track_ids", None)
        write_result(args.output_dir, args.machine, name, payload)

    if ref_emb is not None:
        print("\nSummary (accuracy vs %s):" % reference_name)
        print(
            f"{'config':<16} {'model t/s':>10} {'pipeline t/s':>13} "
            f"{'query p50 ms':>13} {'mAP':>8} {'dMap':>8} {'cos':>8}"
        )
        for name in ordered:
            payload = state["results"].get(name)
            if not payload:
                continue
            best_tps = max(
                (item["tracks_per_sec"] for item in payload.get("model_only", [])),
                default=0.0,
            )
            accuracy = payload["accuracy"]
            print(
                f"{name:<16} {best_tps:>10.2f} "
                f"{payload['pipeline']['tracks_per_sec']:>13.2f} "
                f"{payload['query_latency_ms']['p50_ms']:>13.2f} "
                f"{accuracy['validation_map']:>8.4f} "
                f"{accuracy['map_change']:>+8.4f} "
                f"{accuracy['mean_cosine_to_fp32']:>8.4f}"
            )


if __name__ == "__main__":
    main()
