"""One planner, three depths.

Fast, medium, and slow are not different agents. They are the same
exhaustive lookahead, allowed to see 1, 3, or 4 actions ahead. The leaf
value uses Manhattan distance to the current subgoal, so a lava wall is
a local minimum: one step around the wall looks worse, and the path
through the gap only looks better once the horizon reaches it.

Search never touches the live world. Think-time is charged separately
by the harness, as world ticks that elapse before the chosen action.
"""

from __future__ import annotations

from ttg.config import (
    STONE_FOR_SHELTER,
    WOOD_FOR_PICK,
    WOOD_FOR_SHELTER,
)
from ttg.world import DELTAS, World, manhattan_target

# Fixed order. On an exact value tie the earlier action wins, so replays
# do not depend on hash randomization.
_ACTION_PRIORITY = (
    "attack",
    "craft_pick",
    "build_shelter",
    "eat",
    "move_n",
    "move_e",
    "move_s",
    "move_w",
    "wait",
)


def legal_actions(world: World) -> list[str]:
    actions: list[str] = []
    if world.adjacent_zombie() is not None:
        actions.append("attack")
    if world.wood >= WOOD_FOR_PICK and not world.has_pick:
        actions.append("craft_pick")
    if (
        world.wood >= WOOD_FOR_SHELTER
        and world.stone >= STONE_FOR_SHELTER
        and not world.sheltered
    ):
        actions.append("build_shelter")
    if world.berries > 0 and world.hunger <= 70:
        actions.append("eat")
    for name in ("move_n", "move_e", "move_s", "move_w"):
        dx, dy = DELTAS[name]
        if world.passable(world.px + dx, world.py + dy):
            actions.append(name)
    actions.append("wait")
    return actions


def heuristic(world: World) -> float:
    """Progress potential plus a myopic pull toward the Manhattan subgoal.

    The distance weight is the whole trick. It is large enough that a
    one-step detour around lava looks worse than waiting, and small
    enough that picking up the wood you need is still a win when the
    next subgoal (the quarry) is many tiles away. Deeper search backs
    up the value from a leaf that has already cleared the gap, so the
    same potential makes depth 3 walk around the wall and depth 1 stand
    still.
    """
    if world.dead:
        return -1_000.0
    value = 0.5 * world.health + 0.05 * world.hunger
    value += 25.0 * min(world.wood, 6)
    value += 30.0 * min(world.stone, 3)
    if world.has_pick:
        value += 80.0
    if world.sheltered:
        value += 220.0
        return value
    tx, ty = manhattan_target(world)
    value -= abs(world.px - tx) + abs(world.py - ty)
    dist = world.nearest_zombie_dist()
    if dist <= 1:
        value -= 50.0
    elif dist == 2:
        value -= 18.0
    return value


def plan(world: World, depth: int) -> tuple[str, int]:
    """Return the first action of a depth-limited exhaustive search.

    The second value is the number of action expansions actually
    performed. Callers log it. Nothing here sleeps or invents a result.
    """
    if depth < 1:
        raise ValueError("depth must be >= 1")
    expansions = 0

    def value_of(state: World, remaining: int) -> float:
        nonlocal expansions
        if state.dead or state.sheltered or remaining == 0:
            return heuristic(state)
        best = -1e18
        for action in legal_actions(state):
            expansions += 1
            nxt = state.clone()
            nxt.apply(action)
            best = max(best, value_of(nxt, remaining - 1))
        return best

    best_action = "wait"
    best_value = -1e18
    for action in legal_actions(world):
        expansions += 1
        nxt = world.clone()
        nxt.apply(action)
        value = value_of(nxt, depth - 1)
        if value > best_value:
            best_value = value
            best_action = action
    # Keep the declared priority even if legal_actions order changes.
    if best_action not in _ACTION_PRIORITY:
        raise RuntimeError(f"planner returned unknown action {best_action}")
    return best_action, expansions
