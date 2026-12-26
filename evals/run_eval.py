"""Benchmark scaffold for receipt audit decisions."""

import json
from pathlib import Path

GOLD_LABELS_PATH = Path(__file__).with_name("gold_labels.json")


def main() -> None:
    with GOLD_LABELS_PATH.open("r", encoding="utf-8") as labels_file:
        gold_labels = json.load(labels_file)

    print(f"Loaded {len(gold_labels)} gold labels")


if __name__ == "__main__":
    main()
