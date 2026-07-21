"""
Shared types and helpers used by every task generator.

Design principle: every generated item carries its own ground truth,
computed at generation time by the same code that wrote the question.
There is no human annotation step anywhere in this pipeline -- the
generator IS the answer key.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Optional


@dataclass
class BenchmarkItem:
    """One question in the benchmark, with everything needed to grade it."""

    item_id: str                # stable unique id, derived from content hash
    task_family: str            # e.g. "composition", "constraints", "entity_tracking", "counting"
    difficulty_level: int       # integer difficulty axis (hops, constraint count, ops, etc.)
    prompt: str                 # the exact text sent to the model
    answer: str                 # canonical ground-truth answer (short, exact-matchable)
    grading: str                # which grading function to use (registered by name)
    max_new_tokens: int         # generation budget -- kept tiny to force a terse answer
    meta: dict[str, Any] = field(default_factory=dict)  # anything extra useful for analysis

    def to_json(self) -> dict:
        return asdict(self)


def make_id(*parts: Any) -> str:
    """Deterministic short id from arbitrary content, so regenerating with the
    same seed reproduces identical ids (useful for caching/resuming runs)."""
    h = hashlib.sha256("||".join(str(p) for p in parts).encode()).hexdigest()
    return h[:12]


def dump_items(items: list[BenchmarkItem], path: str) -> None:
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it.to_json(), ensure_ascii=False) + "\n")


def load_items(path: str) -> list[dict]:
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


# ---------------------------------------------------------------------------
# Grading functions. Every one is a pure function: (model_output, item) -> bool
# Kept simple and robust to whitespace/punctuation/case noise a small model
# might introduce, WITHOUT being so lax that wrong answers pass.
# ---------------------------------------------------------------------------

def _normalize(s: str) -> str:
    return " ".join(s.strip().lower().replace("\n", " ").split())


def _strip_punct_edges(s: str) -> str:
    return s.strip(" .,!?;:'\"()[]{}")


def grade_exact_number(output: str, item: dict) -> bool:
    """Extract the first integer (with optional leading minus) in the output
    and compare to the expected integer answer. Robust to models that wrap
    the number in a sentence despite instructions not to."""
    import re

    expected = item["answer"].strip()
    match = re.search(r"-?\d+", output)
    if not match:
        return False
    return match.group(0) == expected


def grade_exact_string(output: str, item: dict) -> bool:
    """Normalize whitespace/case and compare the first line/token-ish chunk.
    Used for single-word or short fixed-vocabulary answers (e.g. a name,
    a room, yes/no)."""
    expected = _normalize(item["answer"])
    got = _normalize(output)
    got = _strip_punct_edges(got)
    # Accept exact match, or expected appearing as the leading answer
    # before the model trails off into extra commentary.
    if got == expected:
        return True
    got_first_line = _normalize(output.splitlines()[0]) if output.splitlines() else got
    got_first_line = _strip_punct_edges(got_first_line)
    if got_first_line == expected:
        return True
    # last resort: expected is the whole leading word-sequence of the output
    got_tokens = got.split()
    exp_tokens = expected.split()
    if len(got_tokens) >= len(exp_tokens) and got_tokens[: len(exp_tokens)] == exp_tokens:
        return True
    return False


def grade_constraint_set(output: str, item: dict) -> bool:
    """For instruction-following items: item['meta']['checks'] is a list of
    (name, callable_source) pairs evaluated against the raw output. All must
    pass. Checks are rebuilt from meta at grading time (see instruction_following.py)."""
    from generators.instruction_following import rebuild_checks

    checks = rebuild_checks(item)
    return all(check(output) for check in checks)


GRADERS: dict[str, Callable[[str, dict], bool]] = {
    "exact_number": grade_exact_number,
    "exact_string": grade_exact_string,
    "constraint_set": grade_constraint_set,
}


def grade(output: str, item: dict) -> bool:
    fn = GRADERS.get(item["grading"])
    if fn is None:
        raise ValueError(f"Unknown grading function: {item['grading']}")
    return fn(output, item)


def seeded_rng(seed: int) -> random.Random:
    return random.Random(seed)
