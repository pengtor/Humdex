import argparse
import copy
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from music_search_engine.clap import PROMPT_MODES, embed_queries, load_clap
from music_search_engine.config import (
    CORRECTED_MODEL_NAME,
    EVAL_DIR,
    PROCESSED_DIR,
    TRACK_IDS_PATH,
)
from music_search_engine.data import load_small_tracks, parse_tags
from music_search_engine.embeddings import save_array
from music_search_engine.index import build_faiss_index, save_index
from music_search_engine.metrics import aggregate, evaluate_embeddings


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a small linear adapter on frozen CLAP audio embeddings."
    )
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--track-ids", type=Path, default=TRACK_IDS_PATH)
    parser.add_argument(
        "--model",
        default=CORRECTED_MODEL_NAME,
        help="CLAP model whose text tower encodes labels and queries.",
    )
    parser.add_argument(
        "--prompt-mode",
        choices=PROMPT_MODES,
        default="raw",
        help="Prompt template used for label and query text.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROCESSED_DIR / "adapter"
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.07,
        help="Logit scale for the label-bank contrastive loss.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--tag-holdout",
        type=float,
        default=0.3,
        help="Fraction of eligible training tags never used as training labels.",
    )
    parser.add_argument(
        "--tag-min-tracks",
        type=int,
        default=5,
        help="A tag must cover this many training tracks to be eligible.",
    )
    parser.add_argument(
        "--probe-min-tracks",
        type=int,
        default=5,
        help="Minimum validation tracks for the held-out tag probe.",
    )
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument(
        "--val-queries",
        type=Path,
        default=EVAL_DIR / "queries_validation.json",
    )
    return parser.parse_args()


class LinearAdapter(nn.Module):
    """Identity-initialized linear projection followed by L2 normalization."""

    def __init__(self, dim):
        super().__init__()
        self.linear = nn.Linear(dim, dim)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(dim))
            self.linear.bias.zero_()

    def forward(self, x):
        return F.normalize(self.linear(x), dim=-1)


def build_tag_queries(val_ids, tags_by_id, groups, min_tracks):
    """Build validation tag queries grouped as held-out vs seen tags."""
    tag_to_tracks = defaultdict(set)
    for track_id in val_ids:
        for tag in tags_by_id.get(track_id, []):
            tag_to_tracks[tag].add(int(track_id))

    result = {}
    for group_name, tag_set in groups.items():
        queries = []
        for tag in sorted(tag_set):
            relevant = tag_to_tracks.get(tag, set())
            if len(relevant) < min_tracks:
                continue
            queries.append(
                {
                    "id": f"tag_{group_name}_{tag}",
                    "type": "tag",
                    "query": tag,
                    "tag": tag,
                    "relevant": sorted(relevant),
                }
            )
        result[group_name] = queries
    return result


def tag_metrics(
    audio_embeddings,
    val_ids,
    all_val_ids,
    query_set,
    query_embeddings,
):
    """Return overall metrics for a list of tag queries."""
    rows = evaluate_embeddings(
        audio_embeddings, val_ids, all_val_ids, query_set, query_embeddings
    )
    return {"num_queries": len(rows), **aggregate(rows)}


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    embeddings = np.load(args.embeddings).astype(np.float32)
    track_ids = np.load(args.track_ids)
    if len(embeddings) != len(track_ids):
        raise SystemExit("Embeddings and track ids have different lengths.")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = (embeddings / np.maximum(norms, 1e-12)).astype(np.float32)
    dim = embeddings.shape[1]

    tracks = load_small_tracks()
    split_by_id = {
        int(track_id): str(split)
        for track_id, split in tracks[("set", "split")].items()
    }
    genre_by_id = {
        int(track_id): genre
        for track_id, genre in tracks[("track", "genre_top")].items()
        if not isinstance(genre, float)
    }
    tags_by_id = {
        int(track_id): parse_tags(tags)
        for track_id, tags in tracks[("track", "tags")].items()
    }

    train_positions = [
        i
        for i, track_id in enumerate(track_ids)
        if split_by_id.get(int(track_id)) == "training"
        and int(track_id) in genre_by_id
    ]
    val_positions = [
        i
        for i, track_id in enumerate(track_ids)
        if split_by_id.get(int(track_id)) == "validation"
    ]
    train_ids = [int(track_ids[i]) for i in train_positions]
    val_ids = track_ids[val_positions]
    val_embeddings = embeddings[val_positions]

    # Count tags on the training split only, then hold out a deterministic 30%.
    tag_counts = defaultdict(int)
    for track_id in train_ids:
        for tag in tags_by_id.get(track_id, []):
            tag_counts[tag] += 1
    eligible_tags = sorted(
        tag for tag, count in tag_counts.items() if count >= args.tag_min_tracks
    )
    rng = random.Random(args.seed)
    heldout_tags = set(
        rng.sample(eligible_tags, round(args.tag_holdout * len(eligible_tags)))
    )
    seen_tags = sorted(set(eligible_tags) - heldout_tags)

    genres = sorted(set(genre_by_id.values()))
    genre_texts = [genre.lower() for genre in genres]
    genre_to_index = {genre.lower(): i for i, genre in enumerate(genres)}

    # Build a unique label bank. Tags that equal a genre share its label.
    label_texts = list(genre_texts)
    label_index = {text: i for i, text in enumerate(label_texts)}
    tag_to_index = {}
    for tag in seen_tags:
        key = tag.lower()
        if key not in label_index:
            label_index[key] = len(label_texts)
            label_texts.append(tag)
        tag_to_index[tag] = label_index[key]

    positive_lists = []
    for track_id in train_ids:
        positives = [genre_to_index[genre_by_id[track_id].lower()]]
        for tag in tags_by_id.get(track_id, []):
            if tag in tag_to_index:
                positives.append(tag_to_index[tag])
        positive_lists.append(sorted(set(positives)))

    queries_path = args.val_queries
    query_payload = json.loads(queries_path.read_text())
    if query_payload.get("split") != "validation":
        raise SystemExit("Adapter early stopping must use the validation split.")
    queries = query_payload["queries"]
    unique_queries = sorted({query["query"] for query in queries})

    print(f"Loading text tower: {args.model}")
    model, processor, device = load_clap(args.model)
    print(f"Encoding {len(label_texts)} labels and {len(unique_queries)} queries")
    label_embeddings = embed_queries(
        model, processor, label_texts, device, args.prompt_mode
    )
    query_embeddings = embed_queries(
        model, processor, unique_queries, device, args.prompt_mode
    )
    query_embedding_by_text = dict(zip(unique_queries, query_embeddings))

    # Validation probe: held-out tags versus seen tags on the validation split.
    all_val_ids = {int(track_id) for track_id in val_ids}
    probe_queries = build_tag_queries(
        val_ids,
        tags_by_id,
        {"heldout": heldout_tags, "seen": set(seen_tags)},
        args.probe_min_tracks,
    )
    probe_texts = sorted(
        {
            query["query"]
            for group_queries in probe_queries.values()
            for query in group_queries
        }
    )
    probe_text_embeddings = embed_queries(
        model, processor, probe_texts, device, args.prompt_mode
    )
    probe_embedding_by_text = dict(zip(probe_texts, probe_text_embeddings))

    def probe_summary(audio_embeddings):
        summary = {}
        for group_name, group_queries in probe_queries.items():
            summary[group_name] = tag_metrics(
                audio_embeddings,
                val_ids,
                all_val_ids,
                group_queries,
                probe_embedding_by_text,
            )
        return summary

    fixed_tag_groups = {
        "heldout": [
            query
            for query in queries
            if query["type"] == "tag" and query.get("tag") in heldout_tags
        ],
        "seen": [
            query
            for query in queries
            if query["type"] == "tag" and query.get("tag") in set(seen_tags)
        ],
    }

    def fixed_tag_summary(audio_embeddings):
        return {
            group: tag_metrics(
                audio_embeddings,
                val_ids,
                all_val_ids,
                group_queries,
                query_embedding_by_text,
            )
            for group, group_queries in fixed_tag_groups.items()
            if group_queries
        }

    base_val_rows = evaluate_embeddings(
        val_embeddings,
        val_ids,
        all_val_ids,
        queries,
        query_embedding_by_text,
    )
    base_val = aggregate(base_val_rows)
    base_probe = probe_summary(val_embeddings)
    base_fixed_tags = fixed_tag_summary(val_embeddings)

    train_x = torch.from_numpy(embeddings[train_positions])
    val_x = torch.from_numpy(val_embeddings)
    label_tensor = torch.from_numpy(label_embeddings)

    adapter = LinearAdapter(dim)
    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    best_state = copy.deepcopy(adapter.state_dict())
    best_map = base_val["map"]
    best_epoch = 0
    patience = 0
    log = []
    train_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        adapter.train()
        order = torch.randperm(len(train_x))
        epoch_losses = []
        for offset in range(0, len(order), args.batch_size):
            batch_positions = order[offset : offset + args.batch_size]
            x = train_x[batch_positions]
            logits = adapter(x) @ label_tensor.T / args.temperature

            positive_mask = torch.zeros_like(logits, dtype=torch.bool)
            for row, position in enumerate(batch_positions.tolist()):
                positive_mask[row, positive_lists[position]] = True
            positive_logits = logits.masked_fill(
                ~positive_mask, torch.finfo(logits.dtype).min
            )
            loss = (
                torch.logsumexp(logits, dim=1)
                - torch.logsumexp(positive_logits, dim=1)
            ).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach()))

        adapter.eval()
        with torch.no_grad():
            val_projected = adapter(val_x).numpy()
        val_rows = evaluate_embeddings(
            val_projected,
            val_ids,
            all_val_ids,
            queries,
            query_embedding_by_text,
        )
        val_stats = aggregate(val_rows)
        train_loss = float(np.mean(epoch_losses))
        log.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_map": val_stats["map"],
                "val_precision_at_10": val_stats["precision_at_10"],
            }
        )
        print(
            f"epoch {epoch:02d} loss {train_loss:.4f} "
            f"val mAP {val_stats['map']:.4f} P@10 {val_stats['precision_at_10']:.4f}"
        )

        if val_stats["map"] > best_map + 1e-9:
            best_map = val_stats["map"]
            best_state = copy.deepcopy(adapter.state_dict())
            best_epoch = epoch
            patience = 0
        else:
            patience += 1
            if patience >= args.patience:
                print(f"Early stopping after {args.patience} epochs without improvement.")
                break

    adapter.load_state_dict(best_state)
    adapter.eval()
    with torch.no_grad():
        adapted = adapter(torch.from_numpy(embeddings)).numpy().astype(np.float32)

    adapted_val_positions = val_positions
    adapted_val_embeddings = adapted[adapted_val_positions]
    adapted_val_rows = evaluate_embeddings(
        adapted_val_embeddings,
        val_ids,
        all_val_ids,
        queries,
        query_embedding_by_text,
    )
    adapted_val = aggregate(adapted_val_rows)
    adapted_probe = probe_summary(adapted_val_embeddings)
    adapted_fixed_tags = fixed_tag_summary(adapted_val_embeddings)

    save_array(output_dir / "audio_embeddings.npy", adapted, np.float32)
    save_array(output_dir / "track_ids.npy", track_ids, np.int64)
    torch.save(best_state, output_dir / "adapter.pt")
    index = build_faiss_index(adapted)
    save_index(index, output_dir / "faiss.index")

    elapsed = time.perf_counter() - start
    result = {
        "embeddings": str(args.embeddings),
        "model": args.model,
        "prompt_mode": args.prompt_mode,
        "output_dir": str(output_dir),
        "hyperparameters": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "temperature": args.temperature,
            "seed": args.seed,
            "tag_holdout": args.tag_holdout,
            "tag_min_tracks": args.tag_min_tracks,
            "patience": args.patience,
        },
        "train_tracks": len(train_ids),
        "tagged_train_tracks": sum(
            1 for track_id in train_ids if tags_by_id.get(track_id)
        ),
        "label_bank_size": len(label_texts),
        "eligible_tags": len(eligible_tags),
        "seen_tags": len(seen_tags),
        "heldout_tags": sorted(heldout_tags),
        "best_epoch": best_epoch,
        "epochs_run": len(log),
        "training_seconds": elapsed,
        "base_validation": base_val,
        "adapted_validation": adapted_val,
        "tag_generalization": {
            "probe_min_tracks": args.probe_min_tracks,
            "probe_base": base_probe,
            "probe_adapted": adapted_probe,
            "fixed_query_base": base_fixed_tags,
            "fixed_query_adapted": adapted_fixed_tags,
        },
        "log": log,
    }
    (output_dir / "training_log.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    (Path("eval") / "results").mkdir(parents=True, exist_ok=True)
    (Path("eval") / "results" / "adapter_training.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )

    print(f"\nBest epoch: {best_epoch}, val mAP {best_map:.4f}")
    print(f"Base val mAP {base_val['map']:.4f} -> adapted {adapted_val['map']:.4f}")
    print(f"Saved adapter outputs to {output_dir}")
    print(f"Total time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
