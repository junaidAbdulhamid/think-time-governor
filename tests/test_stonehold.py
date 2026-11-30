"""Behavior tests. These lock the think-vs-act geometry; they do not hardcode eval scores."""

from __future__ import annotations

from ttg.config import BUDGET_NAMES
from ttg.features import FEATURE_NAMES, featurize
from ttg.governor import LinUCB
from ttg.harness import fixed_allocator, run_episode
from ttg.planner import plan
from ttg.world import (
    bfs_distance,
    generate,
    greedy_step_blocked,
    task_score,
)


def _armed_at_wall(seed: int = 0):
    world = generate(seed)
    world.px, world.py = world.approach
    world.wood = 3
    world.has_pick = True
    world.stone = 0
    return world


def test_maps_are_deterministic_and_in_bounds():
    for seed in range(6):
        first = generate(seed)
        second = generate(seed)
        assert first.grid_rows() == second.grid_rows()
        assert first.approach[0] == 10
        ax, ay = first.approach
        assert first.tile(ax + 1, ay) == 3  # lava
        gx, gy = first.gap
        assert first.tile(gx, gy) == 0  # grass gap
        assert 0 <= first.px < first.w and 0 <= first.py < first.h


def test_stone_requires_a_pick_and_shelter_requires_both():
    world = generate(1)
    world.px, world.py = 14, world.stone_target[1]
    assert world.passable(*world.stone_target) is False
    world.has_pick = True
    assert world.passable(*world.stone_target) is True
    world.wood = 3
    world.stone = 3
    world.apply("build_shelter")
    assert world.sheltered
    assert world.wood == 0
    assert world.stone == 0


def test_zombie_closes_distance_during_idle_ticks():
    world = generate(0)
    world.px, world.py = world.stone_target
    zombie = world.zombies[0]
    before = abs(zombie.x - world.px) + abs(zombie.y - world.py)
    assert before > 1
    world.idle_tick()
    after = abs(zombie.x - world.px) + abs(zombie.y - world.py)
    assert after < before


def test_shallow_search_collects_an_adjacent_tree():
    world = generate(0)
    # Stand on the start tile and confirm some tree is reachable in one step
    # after walking next to it. Place the agent directly beside a known tree.
    world.px, world.py = 3, world.py
    assert world.tile(2, world.py) == 1
    assert world.tile(4, world.py) == 1
    action, _ = plan(world, depth=1)
    assert action in ("move_w", "move_e")
    world.apply(action)
    assert world.wood == 1


def test_deep_search_finds_the_lava_gap_and_shallow_search_does_not():
    world = _armed_at_wall(0)
    assert greedy_step_blocked(world)
    dist_before = bfs_distance(world)

    shallow, shallow_exp = plan(world, depth=1)
    moved = world.clone()
    moved.apply(shallow)
    assert bfs_distance(moved) >= dist_before

    deep, deep_exp = plan(world, depth=3)
    moved = world.clone()
    moved.apply(deep)
    assert bfs_distance(moved) < dist_before
    assert deep_exp > shallow_exp
    assert shallow_exp > 0 and deep_exp > 0


def test_episode_is_deterministic():
    allocator = fixed_allocator("fast")
    first, _ = run_episode(3, allocator, record=False)
    second, _ = run_episode(3, allocator, record=False)
    assert first.score == second.score
    assert first.outcome == second.outcome
    assert first.ticks == second.ticks
    assert first.expansions == second.expansions


def test_slow_budget_expands_more_than_fast_and_costs_more_ticks():
    fast, _ = run_episode(4, fixed_allocator("fast"))
    slow, _ = run_episode(4, fixed_allocator("slow"))
    assert fast.decisions > 0 and slow.decisions > 0
    assert slow.expansions / slow.decisions > fast.expansions / fast.decisions
    assert slow.think_ticks / slow.decisions > fast.think_ticks / fast.decisions
    assert slow.wall_clock_ms / slow.decisions > fast.wall_clock_ms / fast.decisions
    assert fast.outcome == "timeout"
    assert slow.outcome == "timeout"


def test_feature_vector_matches_declared_names():
    world = generate(2)
    vector = featurize(world)
    assert len(vector) == len(FEATURE_NAMES)
    assert vector[0] == 1.0
    assert all(isinstance(value, float) for value in vector)


def test_linucb_exploits_the_rewarded_arm_and_explores_when_uncertain():
    bandit = LinUCB(n_arms=3, n_features=4, alpha=0.4, l2=1.0)
    context = [1.0, 0.2, 0.0, 1.0]
    first = []
    for _ in range(3):
        arm = bandit.choose(context, explore=True)
        first.append(arm)
        bandit.update(arm, context, 0.0)
    assert set(first) == {0, 1, 2}

    good = [1.0, 0.0, 1.0, 0.0]
    for _ in range(25):
        bandit.update(2, good, 2.0)
        bandit.update(0, good, -1.0)
        bandit.update(1, good, -1.0)
    assert bandit.choose(good, explore=False) == 2


def test_task_score_penalizes_death_and_rewards_shelter():
    world = generate(0)
    alive = task_score(world)
    world.dead = True
    world.health = 0
    assert task_score(world) < alive - 50
    world = generate(0)
    world.sheltered = True
    world.tick = 10
    assert task_score(world) > alive + 50


def test_published_seed_fast_stalls_and_medium_finishes():
    fast, _ = run_episode(1000, fixed_allocator("fast"))
    medium, _ = run_episode(1000, fixed_allocator("medium"))
    assert fast.outcome == "timeout"
    assert medium.outcome == "shelter"
    assert medium.score > fast.score + 50
    assert medium.ticks < fast.ticks


def test_budget_names_cover_the_three_policies():
    assert BUDGET_NAMES == ("fast", "medium", "slow")
