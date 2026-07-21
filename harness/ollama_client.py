"""
Thin client around Ollama's local HTTP API (http://localhost:11434).

Key design choice: we set num_predict (Ollama's max-new-tokens knob) to a
small, per-item value taken from the item itself (max_new_tokens, usually
4-40 depending on task). This is deliberate: it forces the model to
produce just the answer instead of a paragraph of reasoning/preamble,
which (a) makes grading reliable via simple string/number matching
instead of needing an LLM judge, and (b) keeps eval fast on CPU.

We also set temperature=0 for determinism -- we want to measure what a
model KNOWS, not sampling luck.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import requests

OLLAMA_URL = "http://localhost:11434/api/generate"


@dataclass
class GenerationResult:
    text: str
    latency_s: float
    error: Optional[str] = None


def generate(
    model: str,
    prompt: str,
    max_new_tokens: int,
    temperature: float = 0.0,
    timeout_s: float = 60.0,
    max_retries: int = 3,
) -> GenerationResult:
    """Call Ollama's /api/generate with a tight token budget.

    Retries on connection errors / timeouts (small local models occasionally
    hiccup under CPU load) but NOT on well-formed error responses.
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": max_new_tokens,
            "temperature": temperature,
            # stop early on a newline for single-line answers -- most of our
            # tasks want one short answer, not multiple lines. Instruction-
            # following (sentences) doesn't set this since it wants a
            # complete sentence which is inherently single-line anyway.
        },
    }

    last_err = None
    for attempt in range(max_retries):
        start = time.time()
        try:
            resp = requests.post(OLLAMA_URL, json=payload, timeout=timeout_s)
            latency = time.time() - start
            if resp.status_code != 200:
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                time.sleep(1.5 * (attempt + 1))
                continue
            data = resp.json()
            text = data.get("response", "")
            return GenerationResult(text=text, latency_s=latency)
        except requests.exceptions.RequestException as e:
            last_err = str(e)
            time.sleep(1.5 * (attempt + 1))
            continue

    return GenerationResult(text="", latency_s=0.0, error=last_err)


def check_ollama_running() -> bool:
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        return r.status_code == 200
    except requests.exceptions.RequestException:
        return False


def list_local_models() -> list[str]:
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        r.raise_for_status()
        data = r.json()
        return [m["name"] for m in data.get("models", [])]
    except requests.exceptions.RequestException:
        return []
