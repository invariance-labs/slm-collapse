"""
Task family: COMPOSITION (multi-hop chained reasoning)

We build a random directed chain of simple facts:

    A relates to B (via some relation)
    B relates to C
    C relates to D
    ...

and ask a question that requires following the chain N hops to the end.
Because we constructed the chain ourselves, we always know the answer:
it's just "what's at the end of the chain."

Two flavors are generated and interleaved:
  1. Arithmetic chains  ("start at X, then op1, then op2, ... then opN")
  2. Relational chains  ("A's <relation> is B, B's <relation> is C, ...")

Both scale the SAME difficulty axis: number of hops (reasoning steps)
that must be composed to reach the final answer. This is deliberately
the axis flagged by prior work as a genuine architectural bottleneck,
not just a knowledge gap.
"""

from __future__ import annotations

import random
from typing import Optional

from generators.common import BenchmarkItem, make_id, seeded_rng

NAMES = [
    "Ava", "Ben", "Cara", "Diego", "Elin", "Farid", "Gina", "Hugo",
    "Isla", "Jonas", "Kira", "Leo", "Mira", "Noah", "Omar", "Priya",
    "Quinn", "Rosa", "Sami", "Tara", "Uma", "Viktor", "Wren", "Xena",
    "Yusuf", "Zara",
]

RELATIONS = [
    ("'s best friend", "friend"),
    ("'s neighbor", "neighbor"),
    ("'s coworker", "coworker"),
    ("'s teammate", "teammate"),
    ("'s cousin", "cousin"),
]


def _gen_relational_chain(rng: random.Random, hops: int, idx: int) -> BenchmarkItem:
    """e.g. Ava's friend is Ben. Ben's friend is Cara. Ben's friend is Cara.
    Who is Ava's friend's friend's friend (3 hops)?"""
    people = rng.sample(NAMES, k=hops + 1)
    rel_phrase, rel_word = rng.choice(RELATIONS)

    facts = []
    for i in range(hops):
        facts.append(f"{people[i]}{rel_phrase} is {people[i+1]}.")
    facts_text = " ".join(facts)

    chain_phrase = (f"{rel_word}'s ") * (hops - 1) + f"{rel_word}"
    question = (
        f"{facts_text} "
        f"Question: who is {people[0]}'s {chain_phrase}? "
        f"Reply with only the name, nothing else."
    )
    answer = people[-1]

    return BenchmarkItem(
        item_id=make_id("composition_relational", hops, idx, answer),
        task_family="composition",
        difficulty_level=hops,
        prompt=question,
        answer=answer,
        grading="exact_string",
        max_new_tokens=6,
        meta={"variant": "relational", "hops": hops, "chain": people},
    )


def _gen_arithmetic_chain(rng: random.Random, hops: int, idx: int) -> BenchmarkItem:
    """e.g. Start with 7. Add 3. Multiply by 2. Subtract 4. What is the result?
    Each hop is a simple op; the model must carry the running value through
    every step, which is exactly what "composition" stresses."""
    value = rng.randint(1, 12)
    start = value
    ops_text = []
    for _ in range(hops):
        op = rng.choice(["add", "subtract", "multiply", "double", "add_small"])
        if op == "add":
            n = rng.randint(2, 9)
            value += n
            ops_text.append(f"add {n}")
        elif op == "subtract":
            n = rng.randint(1, min(9, max(1, value - 1)))
            value -= n
            ops_text.append(f"subtract {n}")
        elif op == "multiply":
            n = rng.choice([2, 3])
            value *= n
            ops_text.append(f"multiply by {n}")
        elif op == "double":
            value *= 2
            ops_text.append("double it")
        else:  # add_small
            n = rng.randint(1, 3)
            value += n
            ops_text.append(f"add {n}")

    ops_str = ", then ".join(ops_text)
    question = (
        f"Start with the number {start}. Then {ops_str}. "
        f"What is the final number? Reply with only the number, nothing else."
    )

    return BenchmarkItem(
        item_id=make_id("composition_arith", hops, idx, value),
        task_family="composition",
        difficulty_level=hops,
        prompt=question,
        answer=str(value),
        grading="exact_number",
        max_new_tokens=8,
        meta={"variant": "arithmetic", "hops": hops, "start": start, "ops": ops_text},
    )


def generate(
    hop_levels: Optional[list[int]] = None,
    per_level: int = 60,
    seed: int = 1234,
) -> list[BenchmarkItem]:
    """Generate composition items across a range of hop counts.

    hop_levels defaults to [1,2,3,4,5,6,8] -- dense at the low end where
    the interesting collapse usually happens, sparser further out.
    per_level items are split evenly between the two chain flavors.
    """
    if hop_levels is None:
        hop_levels = [1, 2, 3, 4, 5, 6, 8]

    rng = seeded_rng(seed)
    items: list[BenchmarkItem] = []

    for hops in hop_levels:
        half = per_level // 2
        for i in range(half):
            items.append(_gen_relational_chain(rng, hops, i))
        for i in range(per_level - half):
            items.append(_gen_arithmetic_chain(rng, hops, i))

    return items


if __name__ == "__main__":
    sample = generate(hop_levels=[1, 3, 5], per_level=4, seed=1)
    for it in sample:
        print(f"[{it.difficulty_level} hops | {it.meta['variant']}] {it.prompt}")
        print(f"  -> answer: {it.answer}\n")
