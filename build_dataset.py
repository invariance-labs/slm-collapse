"""
Build the full benchmark dataset and write it to data/benchmark.jsonl

Run this once to produce the dataset; the eval harness reads from the
saved file, so generation and evaluation are decoupled (you can inspect/
diff the dataset before spending any model-inference time on it).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from generators import composition, instruction_following, entity_tracking, counting
from generators.common import dump_items


def build(per_level: int, out_path: str) -> None:
    print(f"Building dataset with per_level={per_level} ...")

    all_items = []
    all_items += composition.generate(per_level=per_level)
    all_items += instruction_following.generate(per_level=per_level)
    all_items += entity_tracking.generate(per_level=per_level)
    all_items += counting.generate(per_level=per_level)

    dump_items(all_items, out_path)

    print(f"\nWrote {len(all_items)} items to {out_path}\n")

    by_family = Counter(it.task_family for it in all_items)
    print("Items per task family:")
    for fam, n in sorted(by_family.items()):
        print(f"  {fam:22s} {n}")

    print("\nDifficulty levels per family:")
    for fam in sorted(by_family):
        levels = sorted(set(it.difficulty_level for it in all_items if it.task_family == fam))
        print(f"  {fam:22s} {levels}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the SLM benchmark dataset")
    parser.add_argument(
        "--per-level", type=int, default=60,
        help="Items generated per difficulty level per family (default 60). "
             "With 7 levels x 4 families this gives per_level*28 total items "
             "-- default 60 -> 1680 items.",
    )
    parser.add_argument(
        "--out", type=str, default="data/benchmark.jsonl",
        help="Output path for the JSONL dataset",
    )
    args = parser.parse_args()
    build(args.per_level, args.out)
