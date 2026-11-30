"""Run one Stonehold episode under a think-time allocator.

The order on every decision is deliberate:

1. Featurize the live world and choose a budget. The choice cannot see
   the future.
2. Advance the live world by that budget's tick cost. The zombie walks
   and hunger falls. No action is applied yet. This is the overthink
   penalty, including death while thinking.
3. If the agent is still alive, run the real depth-limited search that
   the budget paid for, and apply its first action.
4. Hand a step reward back to the allocator. Training prices latency,
   one step of path progress, damage, and milestones. The episode score
   that gets reported is the separate unshaped task score.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ttg.config import BUDGETS, BUDGET_NAMES
from ttg.features import context_label, featurize
from ttg.planner import plan
from ttg.world import World, bfs_distance, generate, outcome_of, task_score


@dataclass
class EpisodeResult:
    seed: int
    method: str
    score: float
    outcome: str
    ticks: int
    health: int
    decisions: int
    think_ticks: int
    expansions: int
    wall_clock_ms: float
    arm_counts: dict[str, int]
    context_arms: dict[str, dict[str, int]]
    sheltered: bool
    dead: bool


@dataclass
class Allocator:
    """Chooses a budget index. Fixed policies ignore the reward."""

    name: str
    arm: int | None = None
    governor: object | None = None

    def choose(self, features: list[float], explore: bool) -> int:
        if self.arm is not None:
            return self.arm
        assert self.governor is not None
        return int(self.governor.choose(features, explore=explore))  # type: ignore[attr-defined]

    def update(self, arm: int, features: list[float], reward: float) -> None:
        if self.governor is None or self.arm is not None:
            return
        self.governor.update(arm, features, reward)  # type: ignore[attr-defined]


def learning_reward(before: World, after: World, think_ticks: int) -> float:
    """Step reward the bandit actually learns from.

    The reported episode score is task_score. This signal is different
    on purpose: task_score pays +120 for a shelter on a single step,
    which swamps the cost of a few extra think ticks. The bandit needs
    a reward where latency, a one-tile path improvement, damage, and
    milestones are on the same scale. Path deltas larger than one tile
    are milestone changes (the subgoal moved), not movement, so they
    are clipped.
    """
    reward = -0.22 * think_ticks
    if after.dead and not before.dead:
        reward -= 4.0
    else:
        path_delta = bfs_distance(before) - bfs_distance(after)
        reward += 1.25 * max(-1, min(1, path_delta))
    reward -= 0.07 * max(0, before.health - after.health)
    if after.wood > before.wood:
        reward += 0.35 * (after.wood - before.wood)
    if after.stone > before.stone:
        reward += 0.45 * (after.stone - before.stone)
    if after.has_pick and not before.has_pick:
        reward += 0.8
    if after.sheltered and not before.sheltered:
        reward += 2.5
    return reward


def fixed_allocator(budget: str) -> Allocator:
    return Allocator(name=budget, arm=BUDGET_NAMES.index(budget))


def governor_allocator(governor: object) -> Allocator:
    return Allocator(name="governor", governor=governor)


@dataclass
class _Replay:
    frames: list[dict] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)


def run_episode(
    seed: int,
    allocator: Allocator,
    *,
    train: bool = False,
    record: bool = False,
) -> tuple[EpisodeResult, dict | None]:
    world = generate(seed)
    replay = _Replay() if record else None
    if replay is not None:
        replay.frames.append(world.snapshot(phase="start", budget=None, action=None))

    arm_counts = {name: 0 for name in BUDGET_NAMES}
    context_arms: dict[str, dict[str, int]] = {
        "open": {name: 0 for name in BUDGET_NAMES},
        "lava_blocked": {name: 0 for name in BUDGET_NAMES},
        "zombie_near": {name: 0 for name in BUDGET_NAMES},
    }
    think_ticks = 0
    expansions = 0
    wall_ms = 0.0
    decisions = 0

    while not world.done:
        features = featurize(world)
        label = context_label(world)
        started = time.perf_counter()
        arm = allocator.choose(features, explore=train)
        budget = BUDGET_NAMES[arm]
        spec = BUDGETS[budget]
        before_score = task_score(world)
        world_before = world.clone()

        spent = 0
        for _ in range(spec["ticks"]):
            if world.done:
                break
            world.idle_tick()
            spent += 1
            if replay is not None:
                replay.frames.append(
                    world.snapshot(phase="think", budget=budget, action=None)
                )
        think_ticks += spent

        action = None
        expanded = 0
        if not world.done:
            action, expanded = plan(world, spec["depth"])
            expansions += expanded
            world.apply(action)
            if replay is not None:
                replay.frames.append(
                    world.snapshot(phase="act", budget=budget, action=action)
                )

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        wall_ms += elapsed_ms
        after_score = task_score(world)
        raw = after_score - before_score
        shaped = learning_reward(world_before, world, spent)
        if train:
            allocator.update(arm, features, shaped)

        arm_counts[budget] += 1
        context_arms[label][budget] += 1
        decisions += 1
        if replay is not None:
            replay.decisions.append(
                {
                    "tick": world.tick,
                    "budget": budget,
                    "action": action,
                    "label": label,
                    "expansions": expanded,
                    "think_ticks": spent,
                    "wall_clock_ms": round(elapsed_ms, 3),
                    "reward_raw": round(raw, 4),
                    "reward_shaped": round(shaped, 4),
                    "x": world.px,
                    "y": world.py,
                }
            )

    result = EpisodeResult(
        seed=seed,
        method=allocator.name,
        score=task_score(world),
        outcome=outcome_of(world),
        ticks=world.tick,
        health=world.health,
        decisions=decisions,
        think_ticks=think_ticks,
        expansions=expansions,
        wall_clock_ms=wall_ms,
        arm_counts=arm_counts,
        context_arms=context_arms,
        sheltered=world.sheltered and not world.dead,
        dead=world.dead,
    )
    payload = None
    if replay is not None:
        payload = {
            "env": "stonehold",
            "env_kind": "kradlebench-stand-in",
            "seed": seed,
            "method": allocator.name,
            "width": world.w,
            "height": world.h,
            "outcome": result.outcome,
            "score": round(result.score, 4),
            "ticks": result.ticks,
            "health": result.health,
            "approach": list(world.approach),
            "gap": list(world.gap),
            "frames": replay.frames,
            "decisions": replay.decisions,
        }
    return result, payload
