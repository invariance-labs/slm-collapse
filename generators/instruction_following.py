"""
Task family: CONSTRAINTS (instruction-following under load)

We ask the model to produce a short piece of text (a sentence) that must
satisfy N simultaneous constraints. Every constraint is something we can
check with plain code -- word count, forbidden letter, must include a
word, must start/end a certain way, etc. -- so grading is exact, no judge
model needed.

The difficulty axis is the NUMBER of simultaneous constraints (prior work
shows compliance craters as this grows, especially past ~4-8 for small
models). We also record constraint ORDER so position effects (primacy vs.
recency) can be analyzed after the fact from the same data.
"""

from __future__ import annotations

import random
import string
from typing import Callable, Optional

from generators.common import BenchmarkItem, make_id, seeded_rng

TOPICS = [
    "a dog", "the ocean", "a computer", "a mountain", "breakfast",
    "a train", "the moon", "a garden", "music", "a library",
    "a bicycle", "winter", "a river", "coffee", "a city",
]

REQUIRED_WORDS = [
    "quickly", "yesterday", "always", "never", "silently", "bright",
    "ancient", "modern", "small", "loud", "gentle", "sudden",
]

FORBIDDEN_LETTERS = list("aeiou")  # deliberately hard: forbidding a vowel


def _check_word_count(min_w: int, max_w: int) -> tuple[str, Callable[[str], bool]]:
    def check(output: str) -> bool:
        words = output.strip().split()
        return min_w <= len(words) <= max_w

    return (f"word_count_{min_w}_{max_w}", check)


def _check_contains_word(word: str) -> tuple[str, Callable[[str], bool]]:
    def check(output: str) -> bool:
        return word.lower() in output.lower()

    return (f"contains_{word}", check)


def _check_starts_with(letter: str) -> tuple[str, Callable[[str], bool]]:
    def check(output: str) -> bool:
        stripped = output.strip()
        return len(stripped) > 0 and stripped[0].lower() == letter.lower()

    return (f"starts_with_{letter}", check)


def _check_ends_with_period() -> tuple[str, Callable[[str], bool]]:
    def check(output: str) -> bool:
        return output.strip().endswith(".")

    return ("ends_with_period", check)


def _check_no_letter(letter: str) -> tuple[str, Callable[[str], bool]]:
    def check(output: str) -> bool:
        return letter.lower() not in output.lower()

    return (f"forbidden_letter_{letter}", check)


def _check_mentions_topic(topic: str) -> tuple[str, Callable[[str], bool]]:
    # topic phrases like "a dog" -> require "dog" to appear
    key = topic.split()[-1].lower()

    def check(output: str) -> bool:
        return key in output.lower()

    return (f"mentions_{key}", check)


def _check_no_capitals_except_start() -> tuple[str, Callable[[str], bool]]:
    def check(output: str) -> bool:
        stripped = output.strip()
        if not stripped:
            return False
        rest = stripped[1:]
        return rest == rest.lower()

    return ("no_extra_capitals", check)


CONSTRAINT_POOL = [
    "word_count",
    "contains_word",
    "starts_with",
    "ends_period",
    "forbidden_letter",
    "mentions_topic",
    "no_extra_caps",
]


def _instantiate_constraint(kind: str, rng: random.Random) -> tuple[str, str, Callable[[str], bool]]:
    """Returns (human_readable_instruction, check_name, check_fn)."""
    if kind == "word_count":
        n = rng.randint(6, 14)
        lo, hi = max(1, n - 1), n + 1
        name, fn = _check_word_count(lo, hi)
        return (f"use between {lo} and {hi} words", name, fn)
    if kind == "contains_word":
        w = rng.choice(REQUIRED_WORDS)
        name, fn = _check_contains_word(w)
        return (f'include the word "{w}"', name, fn)
    if kind == "starts_with":
        letter = rng.choice(string.ascii_uppercase)
        name, fn = _check_starts_with(letter)
        return (f'start with the letter "{letter}"', name, fn)
    if kind == "ends_period":
        name, fn = _check_ends_with_period()
        return ("end with a period", name, fn)
    if kind == "forbidden_letter":
        letter = rng.choice(FORBIDDEN_LETTERS)
        name, fn = _check_no_letter(letter)
        return (f'not contain the letter "{letter}" anywhere', name, fn)
    if kind == "mentions_topic":
        topic = rng.choice(TOPICS)
        name, fn = _check_mentions_topic(topic)
        return (f"mention {topic}", name, fn)
    if kind == "no_extra_caps":
        name, fn = _check_no_capitals_except_start()
        return ("use no capital letters except the first one", name, fn)
    raise ValueError(kind)


# Registry so grading (in a separate process/run) can rebuild check functions
# from the constraint "kind" + its stored parameters, without needing to
# pickle closures into the JSONL file.
def rebuild_checks(item: dict) -> list[Callable[[str], bool]]:
    fns = []
    for kind, params in item["meta"]["constraint_specs"]:
        if kind == "word_count":
            fns.append(_check_word_count(params["lo"], params["hi"])[1])
        elif kind == "contains_word":
            fns.append(_check_contains_word(params["word"])[1])
        elif kind == "starts_with":
            fns.append(_check_starts_with(params["letter"])[1])
        elif kind == "ends_period":
            fns.append(_check_ends_with_period()[1])
        elif kind == "forbidden_letter":
            fns.append(_check_no_letter(params["letter"])[1])
        elif kind == "mentions_topic":
            fns.append(_check_mentions_topic(params["topic"])[1])
        elif kind == "no_extra_caps":
            fns.append(_check_no_capitals_except_start()[1])
        else:
            raise ValueError(kind)
    return fns


def _instantiate_with_params(kind: str, rng: random.Random) -> tuple[str, dict]:
    """Like _instantiate_constraint but also returns serializable params
    so we can rebuild the exact same check function later for grading."""
    if kind == "word_count":
        n = rng.randint(6, 14)
        lo, hi = max(1, n - 1), n + 1
        return (f"use between {lo} and {hi} words", {"lo": lo, "hi": hi})
    if kind == "contains_word":
        w = rng.choice(REQUIRED_WORDS)
        return (f'include the word "{w}"', {"word": w})
    if kind == "starts_with":
        letter = rng.choice(string.ascii_uppercase)
        return (f'start with the letter "{letter}"', {"letter": letter})
    if kind == "ends_period":
        return ("end with a period", {})
    if kind == "forbidden_letter":
        letter = rng.choice(FORBIDDEN_LETTERS)
        return (f'not contain the letter "{letter}" anywhere', {"letter": letter})
    if kind == "mentions_topic":
        topic = rng.choice(TOPICS)
        return (f"mention {topic}", {"topic": topic})
    if kind == "no_extra_caps":
        return ("use no capital letters except the first one", {})
    raise ValueError(kind)


def _is_solvable(specs: list[tuple[str, dict]]) -> bool:
    """Reject constraint combinations that are mutually exclusive by
    construction (e.g. 'must include word X' + 'must not contain a letter
    that appears in X'). An unsolvable item would fail every model
    regardless of ability, which would corrupt the difficulty signal
    we're trying to measure."""
    by_kind: dict[str, list[dict]] = {}
    for kind, params in specs:
        by_kind.setdefault(kind, []).append(params)

    forbidden_letters = {p["letter"].lower() for p in by_kind.get("forbidden_letter", [])}
    if not forbidden_letters:
        return True  # no forbidden-letter constraint -> nothing else can conflict with it

    required_words = [p["word"] for p in by_kind.get("contains_word", [])]
    for w in required_words:
        if any(letter in w.lower() for letter in forbidden_letters):
            return False

    start_letters = {p["letter"].lower() for p in by_kind.get("starts_with", [])}
    if start_letters & forbidden_letters:
        return False

    topics = [p["topic"] for p in by_kind.get("mentions_topic", [])]
    for t in topics:
        key = t.split()[-1].lower()
        if any(letter in key for letter in forbidden_letters):
            return False

    return True


def _gen_one(rng: random.Random, n_constraints: int, idx: int, max_attempts: int = 50) -> BenchmarkItem:
    for _attempt in range(max_attempts):
        kinds = rng.sample(CONSTRAINT_POOL, k=min(n_constraints, len(CONSTRAINT_POOL)))
        # if we need more constraints than distinct kinds, allow repeats with
        # different random params (e.g. two different "contains_word" constraints)
        while len(kinds) < n_constraints:
            kinds.append(rng.choice(CONSTRAINT_POOL))

        instructions = []
        specs = []
        for kind in kinds:
            instr, params = _instantiate_with_params(kind, rng)
            instructions.append(instr)
            specs.append((kind, params))

        if _is_solvable(specs):
            break
    else:
        raise RuntimeError(
            f"Could not generate a solvable {n_constraints}-constraint item after {max_attempts} attempts"
        )

    numbered = "; ".join(f"({i+1}) {instr}" for i, instr in enumerate(instructions))
    prompt = (
        f"Write exactly one sentence that follows ALL of these rules: {numbered}. "
        f"Reply with only the sentence, nothing else -- no explanation, no quotes."
    )

    return BenchmarkItem(
        item_id=make_id("constraints", n_constraints, idx, numbered),
        task_family="constraints",
        difficulty_level=n_constraints,
        prompt=prompt,
        answer="",  # graded structurally, not against a fixed string
        grading="constraint_set",
        max_new_tokens=40,  # a sentence needs more room than a single token answer
        meta={"constraint_specs": specs, "instructions": instructions},
    )


def generate(
    constraint_levels: Optional[list[int]] = None,
    per_level: int = 60,
    seed: int = 5678,
) -> list[BenchmarkItem]:
    """Generate instruction-following items across constraint counts.

    constraint_levels defaults to [1,2,3,4,6,8,10] -- matches the range
    where prior work observed the steepest compliance drop-off.
    """
    if constraint_levels is None:
        constraint_levels = [1, 2, 3, 4, 6, 8, 10]

    rng = seeded_rng(seed)
    items: list[BenchmarkItem] = []
    for n in constraint_levels:
        for i in range(per_level):
            items.append(_gen_one(rng, n, i))
    return items


if __name__ == "__main__":
    sample = generate(constraint_levels=[1, 3, 6], per_level=3, seed=1)
    for it in sample:
        print(f"[{it.difficulty_level} constraints] {it.prompt}\n")
