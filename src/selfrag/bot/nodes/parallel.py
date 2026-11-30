from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from selfrag.bot.state import State


def run_parallel(state: State, *nodes: Callable[[State], dict]) -> dict:
    """Run independent nodes at the same time and merge their updates.
    `steps` lists are concatenated in the order the nodes were given; other keys must not overlap."""
    with ThreadPoolExecutor(max_workers=len(nodes)) as pool:
        updates = list(pool.map(lambda node: node(state), nodes))
    merged: dict = {}
    steps: list[str] = []
    for update in updates:
        steps += update.get("steps", [])
        merged.update({k: v for k, v in update.items() if k != "steps"})
    merged["steps"] = steps
    return merged
