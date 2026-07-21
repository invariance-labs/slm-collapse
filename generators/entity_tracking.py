"""
Task family: ENTITY_TRACKING (maintaining a world model over updates)

We simulate N containers (boxes/rooms/people) each holding an item, then
apply a sequence of operations that move/swap/replace items, and ask
where a specific item ends up. Because we run the exact same simulation
in code to generate the story, we always know the final ground truth.

The difficulty axis is the NUMBER of state-changing operations applied
before the question is asked -- this directly targets the documented
weakness that small/text-only-pretrained models struggle to keep an
updated internal state across many sequential changes.
"""

from __future__ import annotations

import random
from typing import Optional

from generators.common import BenchmarkItem, make_id, seeded_rng

CONTAINERS = [
    "the red box", "the blue box", "the green box", "the yellow box",
    "the wooden box", "the metal box", "the small box", "the large box",
]

ITEMS = [
    "the key", "the coin", "the ring", "the marble", "the ticket",
    "the pen", "the button", "the stone", "the card", "the whistle",
]


def _gen_one(rng: random.Random, n_ops: int, idx: int) -> BenchmarkItem:
    n_containers = min(len(CONTAINERS), max(3, n_ops // 2 + 2))
    containers = rng.sample(CONTAINERS, k=n_containers)
    n_items = min(len(ITEMS), n_containers)
    items = rng.sample(ITEMS, k=n_items)

    # initial state: container -> item (some containers may start empty if
    # there are more containers than items)
    state: dict[str, Optional[str]] = {c: None for c in containers}
    for c, it in zip(containers, items):
        state[c] = it

    lines = []
    init_desc = "; ".join(
        f"{c} contains {state[c]}" for c in containers if state[c] is not None
    )
    lines.append(f"Initially: {init_desc}.")

    tracked_item = rng.choice(items)

    for step in range(n_ops):
        op = rng.choice(["move", "swap"])
        if op == "move":
            # move an item from its current container to an empty (or any) one
            src_candidates = [c for c in containers if state[c] is not None]
            if not src_candidates:
                continue
            src = rng.choice(src_candidates)
            dst_candidates = [c for c in containers if c != src]
            dst = rng.choice(dst_candidates)
            moved_item = state[src]
            # if dst already has an item, it gets displaced (removed from
            # play conceptually -- simplifies ground truth, still valid English)
            state[src] = None
            state[dst] = moved_item
            lines.append(f"Someone moves {moved_item} from {src} to {dst}.")
        else:  # swap
            candidates = [c for c in containers if state[c] is not None]
            if len(candidates) < 2:
                continue
            c1, c2 = rng.sample(candidates, k=2)
            state[c1], state[c2] = state[c2], state[c1]
            lines.append(f"Someone swaps the contents of {c1} and {c2}.")

    # find final location of tracked_item
    final_container = None
    for c, it in state.items():
        if it == tracked_item:
            final_container = c
            break

    if final_container is None:
        # tracked item was displaced out of play entirely; regenerate with
        # a tracked item guaranteed to survive by re-picking one still present
        surviving = [it for it in state.values() if it is not None]
        if not surviving:
            # extremely rare edge case; fall back to re-running with fewer ops
            return _gen_one(rng, max(1, n_ops - 1), idx)
        tracked_item = rng.choice(surviving)
        for c, it in state.items():
            if it == tracked_item:
                final_container = c
                break

    story = " ".join(lines)
    question = (
        f"{story} Question: which box contains {tracked_item} now? "
        f"Reply with only the box name (e.g. 'the red box'), nothing else."
    )

    return BenchmarkItem(
        item_id=make_id("entity_tracking", n_ops, idx, tracked_item, final_container),
        task_family="entity_tracking",
        difficulty_level=n_ops,
        prompt=question,
        answer=final_container,
        grading="exact_string",
        max_new_tokens=8,
        meta={"n_ops": n_ops, "tracked_item": tracked_item, "n_containers": n_containers},
    )


def generate(
    op_levels: Optional[list[int]] = None,
    per_level: int = 60,
    seed: int = 9012,
) -> list[BenchmarkItem]:
    """Generate entity-tracking items across numbers of state-changing ops.

    op_levels defaults to [1,2,3,4,6,8,10] to match the compositional/
    constraint axes for easy cross-family comparison at "equivalent" depth.
    """
    if op_levels is None:
        op_levels = [1, 2, 3, 4, 6, 8, 10]

    rng = seeded_rng(seed)
    items: list[BenchmarkItem] = []
    for n_ops in op_levels:
        for i in range(per_level):
            items.append(_gen_one(rng, n_ops, i))
    return items


if __name__ == "__main__":
    sample = generate(op_levels=[1, 3, 6], per_level=3, seed=1)
    for it in sample:
        print(f"[{it.difficulty_level} ops] {it.prompt}")
        print(f"  -> answer: {it.answer}\n")
