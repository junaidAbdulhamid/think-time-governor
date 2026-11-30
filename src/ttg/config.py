"""Constants for Stonehold and the think-time budgets.

Stonehold is a real-time grid survival world built as a stand-in for
KradleBench. KradleBench puts agents in live Minecraft, where the world
keeps moving while a model thinks. There was no public Kradle API when
this harness was written (November 2026), so Stonehold is not Minecraft
and it is not an official Kradle evaluation.

The scientific claim this environment is built to host: a fixed think
budget is the wrong policy. Some states need a reflex. Some need a
deeper search. Thinking is not free, because hostile entities move and
the deadline gets closer while the agent deliberates.
"""

from __future__ import annotations

WIDTH = 21
HEIGHT = 21
MAX_TICKS = 240

GRASS = 0
TREE = 1
STONE = 2
LAVA = 3
BERRY = 4

TILE_CHAR = {
    GRASS: ".",
    TREE: "T",
    STONE: "s",
    LAVA: "L",
    BERRY: "b",
}

# Depth is the exhaustive lookahead the planner actually runs.
# Ticks are simulated world-time charged before that plan is applied.
BUDGETS: dict[str, dict[str, int]] = {
    "fast": {"depth": 1, "ticks": 1},
    "medium": {"depth": 3, "ticks": 4},
    "slow": {"depth": 4, "ticks": 9},
}
BUDGET_NAMES: tuple[str, ...] = ("fast", "medium", "slow")

WOOD_FOR_PICK = 3
WOOD_FOR_SHELTER = 3
STONE_FOR_SHELTER = 3

ZOMBIE_AGGRO = 4
ZOMBIE_HP = 2
ZOMBIE_DAMAGE = 12
ATTACK_DAMAGE = 2
PLAYER_HP = 100
HUNGER_START = 80
HUNGER_EVERY = 4
STARVE_DAMAGE = 3
BERRY_RESTORE = 45

# Unshaped task score. Time is part of the score because a live world
# has a deadline: two agents that both build a shelter are not equal if
# one spends the whole episode thinking.
SCORE_WOOD = 8.0
SCORE_STONE = 10.0
SCORE_PICK = 30.0
SCORE_SHELTER = 120.0
SCORE_HEALTH = 0.30
SCORE_HUNGER = 0.03
SCORE_TIME = 0.10
SCORE_DEATH = 100.0
SCORE_SPEED = 0.30  # per unused tick, awarded only when a shelter is built

TRAIN_EPISODES = 40
EVAL_SEED_START = 1000
EVAL_COUNT = 24

LINUCB_ALPHA = 0.8
LINUCB_L2 = 1.0

# A hostile inside this Manhattan distance is the "zombie_near" situation.
ZOMBIE_NEAR = 3
