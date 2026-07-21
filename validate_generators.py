"""
Independent sanity check for every generated item.

This does NOT re-run the generator's own logic -- it re-derives the answer
from the item's stored prompt/meta using separate code paths, to catch
generator bugs (e.g. off-by-one hops, wrong final container, wrong count)
before any model ever sees these prompts. If this script passes, we trust
the dataset's ground truth is correct by construction.
"""

from __future__ import annotations

import sys

from generators import composition, instruction_following, entity_tracking, counting
from generators.common import grade


def validate_composition(items):
    errors = []
    for it in items:
        d = it.to_json()
        if d["meta"]["variant"] == "arithmetic":
            # Recompute independently from stored ops list
            value = d["meta"]["start"]
            for op_text in d["meta"]["ops"]:
                if op_text.startswith("add "):
                    value += int(op_text.split()[-1])
                elif op_text.startswith("subtract "):
                    value -= int(op_text.split()[-1])
                elif op_text.startswith("multiply by "):
                    value *= int(op_text.split()[-1])
                elif op_text == "double it":
                    value *= 2
                else:
                    errors.append((d["item_id"], f"unrecognized op: {op_text}"))
            if str(value) != d["answer"]:
                errors.append((d["item_id"], f"arith mismatch: recomputed {value} != stored {d['answer']}"))
        else:  # relational
            chain = d["meta"]["chain"]
            if chain[-1] != d["answer"]:
                errors.append((d["item_id"], f"chain end {chain[-1]} != answer {d['answer']}"))
            if len(chain) - 1 != d["difficulty_level"]:
                errors.append((d["item_id"], "chain length doesn't match difficulty_level"))
    return errors


def validate_instruction_following(items):
    errors = []
    for it in items:
        d = it.to_json()
        # A hand-crafted string that satisfies every constraint should pass;
        # we can't know such a string in general (constraints can conflict:
        # e.g. "no letter a" + "include word 'always'" is contradictory) --
        # so instead we check structural integrity: constraint count matches
        # difficulty_level, and every constraint spec is well-formed.
        specs = d["meta"]["constraint_specs"]
        if len(specs) != d["difficulty_level"]:
            errors.append((d["item_id"], "constraint count != difficulty_level"))
        for kind, params in specs:
            if kind not in (
                "word_count", "contains_word", "starts_with", "ends_period",
                "forbidden_letter", "mentions_topic", "no_extra_caps",
            ):
                errors.append((d["item_id"], f"unknown constraint kind {kind}"))
    return errors


def check_conflicting_constraints(items):
    """Flag (not fail) items whose constraints are mutually exclusive by
    construction, e.g. 'contains word X' + 'forbidden letter that appears
    in X'. These aren't generator bugs, but they make an item unsolvable
    and should be filtered out of the final dataset."""
    unsolvable = []
    for it in items:
        d = it.to_json()
        specs = dict()
        for kind, params in d["meta"]["constraint_specs"]:
            specs.setdefault(kind, []).append(params)

        forbidden_letters = {p["letter"].lower() for p in specs.get("forbidden_letter", [])}
        required_words = [p["word"] for p in specs.get("contains_word", [])]
        for w in required_words:
            if any(letter in w.lower() for letter in forbidden_letters):
                unsolvable.append(d["item_id"])
                break

        # starts_with letter that's also forbidden
        start_letters = {p["letter"].lower() for p in specs.get("starts_with", [])}
        if start_letters & forbidden_letters:
            unsolvable.append(d["item_id"])

        # mentions_topic word containing a forbidden letter
        topics = [p["topic"] for p in specs.get("mentions_topic", [])]
        for t in topics:
            key = t.split()[-1].lower()
            if any(letter in key for letter in forbidden_letters):
                unsolvable.append(d["item_id"])
                break

    return list(set(unsolvable))


def validate_entity_tracking(items):
    errors = []
    for it in items:
        d = it.to_json()
        # Re-simulate independently by re-parsing the story text
        story_lines = d["prompt"].split(". ")
        state = {}
        for line in story_lines:
            if line.startswith("Initially:"):
                body = line[len("Initially:"):].strip().rstrip(".")
                for clause in body.split(";"):
                    clause = clause.strip()
                    if " contains " in clause:
                        box, item = clause.split(" contains ")
                        state[box.strip()] = item.strip()
            elif line.startswith("Someone moves"):
                # "Someone moves X from BOX_A to BOX_B"
                rest = line[len("Someone moves "):]
                item_part, rest2 = rest.split(" from ")
                box_a, box_b = rest2.split(" to ")
                box_a = box_a.strip()
                box_b = box_b.strip().rstrip(".")
                if state.get(box_a) == item_part.strip():
                    state[box_a] = None
                    state[box_b] = item_part.strip()
            elif line.startswith("Someone swaps"):
                rest = line[len("Someone swaps the contents of "):]
                box_a, box_b = rest.split(" and ")
                box_a = box_a.strip()
                box_b = box_b.strip().rstrip(".")
                state[box_a], state[box_b] = state.get(box_b), state.get(box_a)

        tracked_item = d["meta"]["tracked_item"]
        final = None
        for box, item in state.items():
            if item == tracked_item:
                final = box
                break
        if final != d["answer"]:
            errors.append((d["item_id"], f"resimulated final={final} != stored answer={d['answer']}"))
    return errors


def validate_counting(items):
    errors = []
    for it in items:
        d = it.to_json()
        variant = d["meta"]["variant"]
        if variant == "letter_count":
            recomputed = d["meta"]["text"].count(d["meta"]["letter"])
            if str(recomputed) != d["answer"]:
                errors.append((d["item_id"], f"letter count mismatch: {recomputed} != {d['answer']}"))
        elif variant == "list_property":
            words = d["meta"]["words"]
            prop = d["meta"]["property"]
            if "vowel" in prop:
                recomputed = sum(1 for w in words if w[0] in "aeiou")
            else:
                letter = prop.split('"')[1]
                recomputed = sum(1 for w in words if letter in w)
            if str(recomputed) != d["answer"]:
                errors.append((d["item_id"], f"list property mismatch: {recomputed} != {d['answer']}"))
        elif variant == "position_lookup":
            text = d["meta"]["text"]
            pos = d["meta"]["position"]
            recomputed = text[pos - 1]
            if recomputed != d["answer"]:
                errors.append((d["item_id"], f"position mismatch: {recomputed} != {d['answer']}"))
    return errors


def main():
    print("Generating full-scale datasets for validation...\n")

    comp_items = composition.generate(per_level=60)
    instr_items = instruction_following.generate(per_level=60)
    entity_items = entity_tracking.generate(per_level=60)
    count_items = counting.generate(per_level=60)

    total_errors = 0

    print(f"[composition] {len(comp_items)} items")
    errs = validate_composition(comp_items)
    total_errors += len(errs)
    print(f"  -> {len(errs)} errors" + (f": {errs[:3]}" if errs else ""))

    print(f"[instruction_following] {len(instr_items)} items")
    errs = validate_instruction_following(instr_items)
    unsolvable = check_conflicting_constraints(instr_items)
    total_errors += len(errs) + len(unsolvable)  # unsolvable items are now a hard failure --
    # the generator should reject them at generation time, not produce them
    print(f"  -> {len(errs)} structural errors, {len(unsolvable)} unsolvable (conflicting constraints) items")

    print(f"[entity_tracking] {len(entity_items)} items")
    errs = validate_entity_tracking(entity_items)
    total_errors += len(errs)
    print(f"  -> {len(errs)} errors" + (f": {errs[:3]}" if errs else ""))

    print(f"[counting] {len(count_items)} items")
    errs = validate_counting(count_items)
    total_errors += len(errs)
    print(f"  -> {len(errs)} errors" + (f": {errs[:3]}" if errs else ""))

    print(f"\nTotal items across all families: {len(comp_items) + len(instr_items) + len(entity_items) + len(count_items)}")
    print(f"Total ground-truth errors found: {total_errors}")
    print(f"Unsolvable instruction-following items to filter: {len(unsolvable)}")

    if total_errors > 0:
        print("\nFAILED -- fix generator bugs before proceeding.")
        sys.exit(1)
    else:
        print("\nAll ground truth verified independently. Safe to proceed.")

    return comp_items, instr_items, entity_items, count_items, unsolvable


if __name__ == "__main__":
    main()
