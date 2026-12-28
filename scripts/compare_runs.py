import argparse
import json
from pathlib import Path

import pandas as pd

QUERY_TYPES = ["genre", "tag", "mood"]


def parse_args():
    parser = argparse.ArgumentParser(description="Compare saved evaluation runs.")
    parser.add_argument("files", nargs="+", type=Path, help="Saved result JSON files.")
    args = parser.parse_args()
    if len(args.files) < 2:
        parser.error("Provide at least two result files.")
    return args


def main():
    args = parse_args()
    results = []
    for path in args.files:
        if not path.exists():
            raise SystemExit(f"Missing result file: {path}")
        results.append(json.loads(path.read_text()))

    for path, result in zip(args.files, results):
        settings = result.get("settings", {})
        print(
            f"{path.stem}: model={result.get('model')} "
            f"split={settings.get('split')} "
            f"prompt={settings.get('prompt_mode')} "
            f"index={settings.get('index')}"
        )

    rows = {}
    for query_type in QUERY_TYPES:
        rows[f"{query_type} P@10"] = [
            result["summary"][query_type]["precision_at_10"] for result in results
        ]
        rows[f"{query_type} mAP"] = [
            result["summary"][query_type]["map"] for result in results
        ]
    rows["overall P@10"] = [
        result["summary"]["all"]["precision_at_10"] for result in results
    ]
    rows["overall mAP"] = [result["summary"]["all"]["map"] for result in results]

    frame = pd.DataFrame.from_dict(
        rows, orient="index", columns=[path.stem for path in args.files]
    )
    print()
    print(frame.to_string(float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
