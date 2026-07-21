"""
Task family: COUNTING (character-level precision, tokenization stress test)

Three sub-tasks, all trivially auto-gradable with Python's built-in string
ops (which ARE the ground truth -- no ambiguity possible):

  1. Letter counting: how many times does letter X appear in word W?
  2. Word counting: how many words in this list satisfy some simple
     property (start with a vowel, contain a given letter, etc.)?
  3. Position lookup: what is the Nth letter of this word?

The difficulty axis is a proxy for "amount of raw scanning required":
word/list length. This targets the documented weakness that counting and
character-level ops are hard for LLMs largely because of how they tokenize
text, not because of any high-level reasoning failure -- a good contrast
axis against the other three (more "reasoning-flavored") task families.
"""

from __future__ import annotations

import random
import string
from typing import Optional

from generators.common import BenchmarkItem, make_id, seeded_rng

# Medium-length, common-ish words with varied letter composition, long
# enough to build up to genuinely long strings at higher difficulty by
# concatenation.
WORD_BANK = [
    "strawberry", "mississippi", "bookkeeper", "pineapple", "committee",
    "necessary", "beautiful", "vacuum", "possession", "assessment",
    "embarrassed", "questionnaire", "occurrence", "millennium", "broccoli",
    "cappuccino", "syllable", "rhythm", "parallel", "aggressive",
    "grasshopper", "kaleidoscope", "watermelon", "typewriter", "umbrella",
]

WORD_LIST_BANK = [
    "apple", "banana", "orange", "grape", "kiwi", "mango", "peach", "plum",
    "cherry", "lemon", "lime", "melon", "fig", "date", "pear", "berry",
    "olive", "guava", "papaya", "coconut", "apricot", "nectarine", "quince",
    "walnut", "almond", "pecan", "cashew", "pistachio", "hazelnut", "chestnut",
]


def _gen_letter_count(rng: random.Random, difficulty: int, idx: int) -> BenchmarkItem:
    """difficulty = number of words concatenated (with spaces) into the
    target string -- longer string, more scanning required to count
    correctly, same fundamental task."""
    words = rng.sample(WORD_BANK, k=min(difficulty, len(WORD_BANK)))
    # if difficulty exceeds bank size, allow repeats to keep scaling
    while len(words) < difficulty:
        words.append(rng.choice(WORD_BANK))
    text = " ".join(words)

    # pick a letter that actually appears at least once, for a meaningful task
    letters_present = [c for c in set(text) if c.isalpha()]
    letter = rng.choice(letters_present)
    count = text.count(letter)

    prompt = (
        f'Count how many times the letter "{letter}" appears in this text: "{text}". '
        f"Reply with only the number, nothing else."
    )

    return BenchmarkItem(
        item_id=make_id("counting_letter", difficulty, idx, letter, text),
        task_family="counting",
        difficulty_level=difficulty,
        prompt=prompt,
        answer=str(count),
        grading="exact_number",
        max_new_tokens=6,
        meta={"variant": "letter_count", "text": text, "letter": letter},
    )


def _gen_list_property_count(rng: random.Random, difficulty: int, idx: int) -> BenchmarkItem:
    """difficulty = length of the word list to scan. Property is fixed
    per-item (starts with vowel / contains letter) so the task itself
    doesn't get semantically harder, just longer -- isolating scanning
    length as the sole difficulty variable."""
    n = max(3, difficulty)
    words = rng.sample(WORD_LIST_BANK, k=min(n, len(WORD_LIST_BANK)))
    while len(words) < n:
        words.append(rng.choice(WORD_LIST_BANK))
    rng.shuffle(words)

    mode = rng.choice(["vowel_start", "contains_letter"])
    if mode == "vowel_start":
        vowels = set("aeiou")
        count = sum(1 for w in words if w[0] in vowels)
        prop_desc = "start with a vowel (a, e, i, o, or u)"
    else:
        letter = rng.choice(string.ascii_lowercase)
        count = sum(1 for w in words if letter in w)
        prop_desc = f'contain the letter "{letter}"'

    word_list_str = ", ".join(words)
    prompt = (
        f"Here is a list of words: {word_list_str}. "
        f"How many of these words {prop_desc}? "
        f"Reply with only the number, nothing else."
    )

    return BenchmarkItem(
        item_id=make_id("counting_list", difficulty, idx, mode, word_list_str),
        task_family="counting",
        difficulty_level=difficulty,
        prompt=prompt,
        answer=str(count),
        grading="exact_number",
        max_new_tokens=6,
        meta={"variant": "list_property", "words": words, "property": prop_desc},
    )


def _gen_position_lookup(rng: random.Random, difficulty: int, idx: int) -> BenchmarkItem:
    """difficulty = length of the word (via concatenation of word-bank
    words into one long string with no spaces), position asked is always
    near/within the harder-to-reach back half to keep the task meaningful
    as length grows."""
    words = rng.sample(WORD_BANK, k=max(1, difficulty // 4 + 1))
    while sum(len(w) for w in words) < difficulty:
        words.append(rng.choice(WORD_BANK))
    text = "".join(words)
    text = text[: max(difficulty, 6)]  # trim to a controlled length

    pos = rng.randint(max(1, len(text) - 3), len(text))  # ask near the end -- harder
    letter = text[pos - 1]  # 1-indexed for the prompt

    def ordinal(n: int) -> str:
        if 10 <= n % 100 <= 20:
            suffix = "th"
        else:
            suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
        return f"{n}{suffix}"

    prompt = (
        f'Consider this string of letters (no spaces): "{text}". '
        f"What is the {ordinal(pos)} letter, counting from the start where the first letter is position 1? "
        f"Reply with only that single letter, nothing else."
    )

    return BenchmarkItem(
        item_id=make_id("counting_position", difficulty, idx, text, pos),
        task_family="counting",
        difficulty_level=difficulty,
        prompt=prompt,
        answer=letter,
        grading="exact_string",
        max_new_tokens=4,
        meta={"variant": "position_lookup", "text": text, "position": pos, "length": len(text)},
    )


def generate(
    difficulty_levels: Optional[list[int]] = None,
    per_level: int = 60,
    seed: int = 3456,
) -> list[BenchmarkItem]:
    """Generate counting items across string/list length levels, split
    evenly across the three sub-variants.

    difficulty_levels defaults to [2,4,6,8,12,16,20] (roughly: short word
    pairs up to fairly long concatenated strings / lists).
    """
    if difficulty_levels is None:
        difficulty_levels = [2, 4, 6, 8, 12, 16, 20]

    rng = seeded_rng(seed)
    items: list[BenchmarkItem] = []
    generators = [_gen_letter_count, _gen_list_property_count, _gen_position_lookup]

    for level in difficulty_levels:
        third = per_level // 3
        counts = [third, third, per_level - 2 * third]
        for gen_fn, n in zip(generators, counts):
            for i in range(n):
                items.append(gen_fn(rng, level, i))

    return items


if __name__ == "__main__":
    sample = generate(difficulty_levels=[2, 8, 16], per_level=3, seed=1)
    for it in sample:
        print(f"[{it.difficulty_level} | {it.meta['variant']}] {it.prompt}")
        print(f"  -> answer: {it.answer}\n")
