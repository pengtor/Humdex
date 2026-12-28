import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from music_search_engine.config import (
    CORRECTED_MODEL_NAME,
    INDEX_PATH,
    MODEL_NAME,
    RESULTS_DIR,
)

# These defaults are filled in from the validation ablation: the honest
# "before" is the original Phase 2 checkpoint, the "after" is the best
# validation setup. Both are run on the test split only here.
BEST = {
    "model": CORRECTED_MODEL_NAME,
    "index": "data/processed/adapter/faiss.index",
    "prompt_mode": "ensemble",
}
BASELINE = {
    "model": MODEL_NAME,
    "index": str(INDEX_PATH),
    "prompt_mode": "raw",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run baseline and best setup on the test split and compare."
    )
    parser.add_argument("--run-prefix", default="final")
    parser.add_argument("--baseline-model", default=BASELINE["model"])
    parser.add_argument("--baseline-index", type=Path, default=Path(BASELINE["index"]))
    parser.add_argument("--baseline-prompt", default=BASELINE["prompt_mode"])
    parser.add_argument("--best-model", default=BEST["model"])
    parser.add_argument("--best-index", type=Path, default=Path(BEST["index"]))
    parser.add_argument("--best-prompt", default=BEST["prompt_mode"])
    return parser.parse_args()


def run_eval(run_name, model, index, prompt_mode):
    command = [
        sys.executable,
        "scripts/evaluate.py",
        "--split",
        "test",
        "--run-name",
        run_name,
        "--model",
        model,
        "--index",
        str(index),
        "--prompt-mode",
        prompt_mode,
    ]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)
    return json.loads((RESULTS_DIR / f"{run_name}.json").read_text())


def main():
    args = parse_args()
    baseline = run_eval(
        f"{args.run_prefix}_baseline",
        args.baseline_model,
        args.baseline_index,
        args.baseline_prompt,
    )
    best = run_eval(
        f"{args.run_prefix}_best",
        args.best_model,
        args.best_index,
        args.best_prompt,
    )

    rows = []
    for query_type, label in [
        ("all", "Overall"),
        ("genre", "Genre"),
        ("tag", "Tag"),
        ("mood", "Mood"),
    ]:
        before = baseline["summary"][query_type]
        after = best["summary"][query_type]
        for metric, metric_label in [
            ("precision_at_10", "P@10"),
            ("map", "mAP"),
        ]:
            rows.append(
                {
                    "Query type": label,
                    "Metric": metric_label,
                    "Before": before[metric],
                    "After": after[metric],
                    "Change": after[metric] - before[metric],
                }
            )
    rows.append(
        {
            "Query type": "Overall",
            "Metric": "Random P@10",
            "Before": baseline["summary"]["all"]["random_precision_at_10"],
            "After": best["summary"]["all"]["random_precision_at_10"],
            "Change": best["summary"]["all"]["random_precision_at_10"]
            - baseline["summary"]["all"]["random_precision_at_10"],
        }
    )
    rows.append(
        {
            "Query type": "Overall",
            "Metric": "Random mAP",
            "Before": baseline["summary"]["all"]["random_map"],
            "After": best["summary"]["all"]["random_map"],
            "Change": best["summary"]["all"]["random_map"]
            - baseline["summary"]["all"]["random_map"],
        }
    )

    frame = pd.DataFrame(rows)
    print("\nTEST SPLIT BEFORE / AFTER")
    print(f"Before: {args.baseline_model} | {args.baseline_index} | {args.baseline_prompt}")
    print(f"After:  {args.best_model} | {args.best_index} | {args.best_prompt}")
    print(
        frame.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )
    print(f"\nSaved {RESULTS_DIR / f'{args.run_prefix}_baseline.json'}")
    print(f"Saved {RESULTS_DIR / f'{args.run_prefix}_best.json'}")


if __name__ == "__main__":
    main()
