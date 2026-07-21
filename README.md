# SLM-Collapse

**Where do small language models actually break?**

SLM-Collapse is a procedurally generated, self-verifying benchmark that finds the exact point where small language models (0.5B–4B parameters) stop working — not just an aggregate accuracy score, but the specific difficulty level, task type, and failure mechanism behind every collapse.

Fourteen open-weight models, four task families, a controlled difficulty sweep from 1 to 20, and **zero human-annotated labels anywhere in the pipeline**.

> Every item's ground truth is computed by the same deterministic code that writes the question, and independently re-verified by a second implementation across all 45,872 graded responses — with **zero mismatches**.

---

## The headline result

| Model | Accuracy |
|---|---|
| Llama 3.2 3B | 44.1% |
| Gemma 3 4B | 43.6% |
| Qwen 2.5 3B | 39.6% |
| Gemma 2 2B | 37.5% |
| Phi-3 Mini | 35.6% |
| Gemma 3 1B | 30.7% |
| Qwen 2.5 1.5B | 29.9% |
| Qwen 2.5 0.5B | 24.2% |
| SmolLM2 1.7B | 23.5% |
| Llama 3.2 1B | 21.6% |
| Granite 3.1 MoE 1B | 13.2% |
| TinyLlama 1.1B † | 2.8% |
| StableLM 2 1.6B † | 1.9% |
| DeepSeek-R1 1.5B † | 0.6% |

† These two models produced degenerate output under the fixed response budget (see [Findings](#findings)) and are not directly comparable on raw accuracy alone.

But the accuracy leaderboard isn't the interesting part. Three things are:

1. **Instruction-following collapses before reasoning does.** Every model falls below 50% compliance once a prompt carries more than two or three simultaneous constraints — regardless of overall rank.
2. **A large share of "wrong" answers aren't reasoning failures at all.** Several models know the correct answer but fail to state it within a terse token budget — the accuracy gap between the best and worst model shrinks substantially once you separate formatting failures from genuine reasoning failures.
3. **Accuracy and speed don't track together.** The most accurate model isn't the most efficient one — Qwen 2.5 0.5B answers roughly twice as fast as the top-ranked model for a fraction of the latency cost, reshuffling the practical leaderboard entirely.

---

## Why this benchmark is different

Most small-model benchmarks report one aggregate score. That number can't tell you *why* a model failed, whether a fresh test set is possible without re-annotating everything, or whether the benchmark's own labels are trustworthy. SLM-Collapse is built to answer all three:

- **Traceable.** Each of the four task families sweeps exactly one difficulty axis (number of reasoning hops, number of simultaneous constraints, number of state-changing operations, or length of text to scan), so a score decline points to a specific mechanism instead of an unspecified mix of item difficulties.
- **Contamination-resistant.** Every item is produced by a seeded, deterministic generator, not sourced from a fixed, scrapeable pool. Run the generator with a new seed and you get a completely fresh, previously unseen test set on demand.
- **Annotation-free, and independently verified.** The generator that writes each question also computes its own ground truth as a byproduct — there's no separate human labeling step to get wrong. A second, independently written script re-derives every expected answer from scratch and confirms it matches. Zero mismatches across 45,872 checks.

---

## The four task families

| Family | Stresses | Difficulty axis | Example |
|---|---|---|---|
| **Composition** | Chained, multi-step reasoning | Number of hops (1–8) | *"A's friend is B. B's friend is C. Who is A's friend's friend?"* |
| **Constraints** | Simultaneous instruction-following | Number of constraints (1–10) | *"Write one sentence: (1) 6–14 words, (2) mentions a bicycle, (3) starts with 'T'..."* |
| **Entity tracking** | Maintaining state across updates | Number of operations (1–10) | *"The key is in the red box. It moves to the blue box. Where is it now?"* |
| **Counting** | Character-level precision | Length of text to scan (2–20) | *"How many times does 'r' appear in 'strawberry'?"* |

---

## Quickstart

```bash
git clone https://github.com/<your-username>/slm-collapse.git
cd slm-collapse
pip install -r requirements.txt
```

### Use the dataset (no evaluation needed)

The 2,800-item benchmark ships ready to use in `data/benchmark.jsonl` — no build step required:

```python
import json

items = [json.loads(line) for line in open("data/benchmark.jsonl")]
print(items[0])
# {'item_id': '...', 'task_family': 'composition', 'difficulty_level': 1,
#  'prompt': "Yusuf's best friend is Omar. Question: ...", 'answer': 'Omar',
#  'grading': 'exact_string', 'max_new_tokens': 6, ...}
```

### Use the real results (39,200 graded responses across 14 models)

The full results ship gzipped in `results/` to keep the repo light. Load them in one line:

```python
from scripts.load_results import load_results

df = load_results()   # returns a pandas DataFrame, decompresses automatically
print(df.groupby("model")["is_correct"].mean().sort_values(ascending=False))
```

Or, if you'd rather have a plain `.csv` on disk (e.g. to open in a spreadsheet):

```bash
python3 scripts/load_results.py --extract
# writes results/20b_all_raw_results.csv
```

### Regenerate the dataset from scratch (e.g. with a new seed, to avoid contamination)

```bash
python3 build_dataset.py --per-level 100 --out data/benchmark.jsonl
```

`--per-level` controls items per difficulty level per family. The default 100 → 7 levels × 4 families × 100 = **2,800 items**, matching the results shipped in this repo. Bump it up for tighter statistics, or edit the seed inside the generator calls for a completely fresh, previously-unseen instance.

### Verify the ground truth yourself

```bash
python3 validate_generators.py
```

This independently re-derives every expected answer using a separate code path and confirms it against the generator's own output. Should report **0 errors**.

### Evaluate your own model

If you have [Ollama](https://ollama.com) running locally:

```bash
python3 run_eval.py --models qwen2.5:0.5b llama3.2:1b --dataset data/benchmark.jsonl
```

Results stream incrementally to `results/<model>.jsonl` and the run is fully resumable — kill it and rerun the same command, already-completed items are skipped automatically.

### Reproduce every figure and analysis in the paper

```bash
cd figures
python3 fig1_collapse_curves.py          # accuracy vs. difficulty, all 4 families
python3 fig2_leaderboard_and_failures.py # leaderboard + failure-mode breakdown
python3 fig3_speed_and_constraints.py    # speed/accuracy tradeoff + constraint sensitivity
python3 fig6_family_variability.py       # box-plot accuracy spread by family

cd ../analysis
python3 deep_analysis.py                 # latency, wordiness, consistency, efficiency scoring
python3 analyze_all.py --results-dir ../results --dataset ../data/benchmark.jsonl
```

---

## Findings

**Two models are flagged, not excluded.** DeepSeek-R1-Distill 1.5B and StableLM 2 1.6B score near zero across nearly every task, in sharp contrast to their parameter count. Their failures are dominated by response formatting, not task knowledge: DeepSeek-R1-Distill produces no parseable output at all in the overwhelming majority of items, consistent with a reasoning-distilled model emitting internal reasoning tokens that get truncated by the tight token budget before any answer is reached. They're kept in every result (marked with a dashed line or †) rather than dropped, since a small model deployed on a token-constrained interface may exhibit exactly this failure pattern in practice.

**Instruction-following is the earliest, most universal bottleneck.** Average compliance across all fourteen models falls from 64% at one constraint to 43% at two, 32% at three, and below 5% by eight simultaneous constraints — a steady decline with no plateau, steeper than the composition-family decline where several models level off rather than continuing to fall.

**A meaningful share of "wrong" is actually "didn't say it right."** Response length tells the story: several models' incorrect answers run measurably longer than their correct ones — StableLM 2 1.6B's wrong answers average 12 words more than its correct ones, the largest gap in the panel — consistent with padding, hedging, or rambling specifically when the model doesn't actually know the answer.

**Speed and accuracy don't move together.** The efficient frontier (models where no other model in the panel is both faster and more accurate) includes several mid-ranked models by raw accuracy, while the second-most-accurate model overall is also the single slowest model tested — nearly double the latency of the next-slowest model, and off the efficient frontier entirely.

---

## Repository structure

```
slm-collapse/
├── generators/               # the four task-family generators (pure functions: seed -> question + answer)
│   ├── common.py              # shared types, grading functions
│   ├── composition.py
│   ├── instruction_following.py
│   ├── entity_tracking.py
│   └── counting.py
├── harness/
│   └── ollama_client.py       # thin wrapper around Ollama's local HTTP API
├── data/
│   └── benchmark.jsonl        # the 2,800-item dataset, ready to use
├── results/
│   └── 20b_all_raw_results.csv.gz   # 39,200 graded responses, 14 models (gzipped, ~2MB)
├── figures/                   # every figure script + rendered PDF from the paper
├── analysis/
│   ├── analyze_all.py         # 20-section analysis: collapse curves, leaderboards, heatmaps, ranking stability...
│   └── deep_analysis.py       # latency, wordiness gap, consistency profile, efficiency scoring
├── scripts/
│   └── load_results.py        # one-line convenience loader for the results dataset
├── build_dataset.py           # regenerate the dataset (any seed, any size)
├── validate_generators.py     # independent ground-truth verification (0 errors, 45,872 checks)
├── run_eval.py                # evaluate any Ollama model against the benchmark, fully resumable
└── requirements.txt
```

---

## Models evaluated

Llama 3.2 (1B, 3B) · Gemma 2 (2B) · Gemma 3 (1B, 4B) · Qwen 2.5 (0.5B, 1.5B, 3B) · Phi-3 Mini · SmolLM2 (1.7B) · TinyLlama (1.1B) · StableLM 2 (1.6B) · DeepSeek-R1-Distill (1.5B) · Granite 3.1 MoE (1B)

All models were run locally via [Ollama](https://ollama.com) on consumer CPU hardware, temperature 0, with a tight per-item token budget (4–40 tokens depending on task) to force terse, checkable answers rather than free-form reasoning.

---

## Citing this work

```bibtex
@misc{swarna2026slmcollapse,
  title  = {Where Small Language Models Break: A Procedurally Generated, Self-Verifying Benchmark Across Fourteen Models},
  author = {Swarna, Koushik},
  year   = {2026},
  note   = {Invariance Labs}
}
```

## License

MIT — see [LICENSE](LICENSE).
