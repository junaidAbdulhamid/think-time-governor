"""Context vector for the think-time bandit.

The bandit does not see the grid. It sees which kind of decision this
step is, as a one-hot:

- open: the greedy step is legal and no zombie is close
- lava_blocked: the Manhattan-improving step is blocked, so one-step
  lookahead cannot route around the hazard
- zombie_near: a hostile is within three tiles and will arrive during
  a long think

One-hot features make the three situations independent inside LinUCB.
A Kradle adapter would set the same three bits from Minecraft: clear
ground, a plan the reflex policy cannot execute, or a threat already
in contact range. The governor never sees Stonehold-specific tiles.
"""

from __future__ import annotations

from ttg.config import ZOMBIE_NEAR
from ttg.world import World, greedy_step_blocked

FEATURE_NAMES: tuple[str, ...] = ("open", "lava_blocked", "zombie_near")


def context_label(world: World) -> str:
    """Situation bit. This is the whole context the bandit conditions on."""
    if world.nearest_zombie_dist() <= ZOMBIE_NEAR:
        return "zombie_near"
    if greedy_step_blocked(world):
        return "lava_blocked"
    return "open"


def featurize(world: World) -> list[float]:
    label = context_label(world)
    return [1.0 if label == name else 0.0 for name in FEATURE_NAMES]
