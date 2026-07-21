# SLM-Collapse
 
A procedurally generated, self-verifying benchmark for finding where small language models (0.5B–4B parameters) break down.
 
**Paper:** [Where Small Language Models Break: A Procedurally Generated, Self-Verifying Benchmark Across Fourteen Models](https://invariance-labs.github.io/assets/slm-collapse.pdf)
 
Fourteen open-weight models, four task families (chained reasoning, simultaneous instruction-following, state tracking, character-level counting), a controlled difficulty sweep per family, and zero human-annotated labels anywhere in the pipeline — every item's ground truth is computed by the same deterministic code that writes the question, and independently re-verified by a second implementation across all 45,872 graded responses with zero mismatches.
 
---
 
## Leaderboard
 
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
 
† Flagged models — see the paper for why these two are not directly comparable to the rest on raw accuracy alone.
 
---
 
## Quickstart
 
```bash
git clone https://github.com/<your-username>/slm-collapse.git
cd slm-collapse
pip install -r requirements.txt
```
 
### Use the dataset
 
The 2,800-item benchmark ships ready to use in `data/benchmark.jsonl`:
 
```python
import json
 
items = [json.loads(line) for line in open("data/benchmark.jsonl")]
print(items[0])
```
 
### Load the full results (39,200 graded responses, 14 models)
 
Ships gzipped in `results/` to keep the repo light:
 
```python
from scripts.load_results import load_results
 
df = load_results()
```
 
Or extract a plain `.csv` to disk:
 
```bash
python3 scripts/load_results.py --extract
```
 
### Regenerate the dataset (e.g. with a new seed, for a contamination-free instance)
 
```bash
python3 build_dataset.py --per-level 100 --out data/benchmark.jsonl
```
 
### Verify the ground truth
 
```bash
python3 validate_generators.py
# independently re-derives every expected answer from a separate code path -- should report 0 errors
```
 
### Evaluate a model
 
Requires [Ollama](https://ollama.com) running locally:
 
```bash
python3 run_eval.py --models qwen2.5:0.5b llama3.2:1b --dataset data/benchmark.jsonl
```
 
Streams results to `results/<model>.jsonl` incrementally; fully resumable if interrupted.
 
### Reproduce the figures and analysis
 
```bash
cd figures
python3 fig1_collapse_curves.py
python3 fig2_leaderboard_and_failures.py
python3 fig3_speed_and_constraints.py
python3 fig6_family_variability.py
 
cd ../analysis
python3 deep_analysis.py
python3 analyze_all.py --results-dir ../results --dataset ../data/benchmark.jsonl
```
 
---
 
## Repository structure
 
```
slm-collapse/
├── generators/               # task-family generators (pure functions: seed -> question + answer)
├── harness/                  # Ollama client wrapper
├── data/benchmark.jsonl      # the 2,800-item dataset
├── results/                  # 39,200 graded responses, 14 models (gzipped)
├── figures/                  # figure scripts + rendered PDFs
├── analysis/                 # collapse curves, leaderboards, latency, wordiness, efficiency scoring
├── scripts/load_results.py   # convenience loader for the results dataset
├── build_dataset.py          # regenerate the dataset (any seed, any size)
├── validate_generators.py    # independent ground-truth verification
├── run_eval.py                # evaluate any Ollama model, fully resumable
└── requirements.txt
```
 
---
 
## Models evaluated
 
Llama 3.2 (1B, 3B) · Gemma 2 (2B) · Gemma 3 (1B, 4B) · Qwen 2.5 (0.5B, 1.5B, 3B) · Phi-3 Mini · SmolLM2 (1.7B) · TinyLlama (1.1B) · StableLM 2 (1.6B) · DeepSeek-R1-Distill (1.5B) · Granite 3.1 MoE (1B)
 
All run locally via Ollama on consumer CPU hardware, temperature 0, with a tight per-item token budget (4–40 tokens depending on task).
 
---
 
## Citing this work
 
```bibtex
@misc{swarna2026slmcollapse,
  title  = {Where Small Language Models Break: A Procedurally Generated, Self-Verifying Benchmark Across Fourteen Models},
  author = {Swarna, Koushik},
  year   = {2026},
  note   = {Invariance Labs},
  url    = {https://invariance-labs.github.io/assets/slm-collapse.pdf}
}
```
 
## License
 
MIT — see [LICENSE](LICENSE).
 
