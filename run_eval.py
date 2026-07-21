"""
Run one or more Ollama models against the benchmark dataset.

Usage:
    python3 run_eval.py --models qwen2.5:0.5b llama3.2:1b --dataset data/benchmark.jsonl

Results are streamed to results/<model>.jsonl as they complete, one line
per (item, model) pair, so a killed/interrupted run can be resumed without
redoing work already done (we skip item_ids already present in the output
file for that model).

Parsing/grading logic:
  - Every item specifies its own max_new_tokens (tight budget, 4-40 tokens)
    so the model is forced to answer tersely instead of padding with
    reasoning or commentary.
  - Grading (see generators/common.py) is fully automatic:
      * exact_number  -> regex-extract first integer, compare
      * exact_string  -> normalize whitespace/case/punctuation, compare
      * constraint_set -> run all structural checks (word count, forbidden
        letters, etc.) against the raw text
  - We ALSO store the raw model output for every item, so you can always
    go back and manually audit grading decisions later.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

from generators.common import load_items, grade
from harness.ollama_client import generate, check_ollama_running, list_local_models


def already_done_ids(results_path: str) -> set[str]:
    if not os.path.exists(results_path):
        return set()
    done = set()
    with open(results_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done.add(rec["item_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def run_model(model: str, items: list[dict], results_dir: str, limit: int | None = None) -> None:
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, f"{model.replace(':', '_')}.jsonl")

    done_ids = already_done_ids(results_path)
    todo = [it for it in items if it["item_id"] not in done_ids]
    if limit is not None:
        todo = todo[:limit]

    print(f"\n=== {model} ===")
    print(f"  total items: {len(items)} | already done: {len(done_ids)} | to run: {len(todo)}")

    if not todo:
        print("  nothing to do, skipping.")
        return

    correct_running = 0
    n_running = 0
    t_start = time.time()

    with open(results_path, "a") as out_f:
        for i, item in enumerate(todo):
            result = generate(
                model=model,
                prompt=item["prompt"],
                max_new_tokens=item["max_new_tokens"],
            )

            if result.error:
                record = {
                    "item_id": item["item_id"],
                    "model": model,
                    "task_family": item["task_family"],
                    "difficulty_level": item["difficulty_level"],
                    "prompt": item["prompt"],
                    "expected": item["answer"],
                    "raw_output": None,
                    "is_correct": False,
                    "error": result.error,
                    "latency_s": None,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            else:
                is_correct = grade(result.text, item)
                record = {
                    "item_id": item["item_id"],
                    "model": model,
                    "task_family": item["task_family"],
                    "difficulty_level": item["difficulty_level"],
                    "prompt": item["prompt"],
                    "expected": item["answer"],
                    "raw_output": result.text,
                    "is_correct": is_correct,
                    "error": None,
                    "latency_s": round(result.latency_s, 3),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                correct_running += int(is_correct)
                n_running += 1

            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()

            if (i + 1) % 25 == 0 or (i + 1) == len(todo):
                elapsed = time.time() - t_start
                rate = (i + 1) / elapsed if elapsed > 0 else 0
                acc = correct_running / n_running if n_running else 0.0
                print(
                    f"  [{i+1}/{len(todo)}] running_acc={acc:.1%} "
                    f"elapsed={elapsed:.0f}s ({rate:.2f} items/s)"
                )

    print(f"  done. results appended to {results_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Ollama models on the SLM benchmark")
    parser.add_argument("--models", nargs="+", required=True, help="Ollama model tags, e.g. qwen2.5:0.5b")
    parser.add_argument("--dataset", type=str, default="data/benchmark.jsonl")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--limit", type=int, default=None, help="Cap items per model (for quick smoke tests)")
    parser.add_argument("--family", type=str, default=None, help="Only run one task family (for quick tests)")
    args = parser.parse_args()

    if not check_ollama_running():
        print("ERROR: Ollama doesn't seem to be running at http://localhost:11434")
        print("Start it with `ollama serve` (or open the Ollama app) and try again.")
        sys.exit(1)

    local_models = list_local_models()
    for m in args.models:
        if m not in local_models:
            print(f"WARNING: '{m}' not found in `ollama list`. Available models: {local_models}")

    items = load_items(args.dataset)
    if args.family:
        items = [it for it in items if it["task_family"] == args.family]
    print(f"Loaded {len(items)} items from {args.dataset}" + (f" (family={args.family})" if args.family else ""))

    for model in args.models:
        run_model(model, items, args.results_dir, limit=args.limit)

    print("\nAll requested models complete. Run `python3 analyze_results.py` to see the report.")


if __name__ == "__main__":
    main()
