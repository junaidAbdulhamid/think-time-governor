"""Harness boundary for a future KradleBench submission.

KradleBench (announced 18 November 2026) evaluates agents in live
Minecraft worlds. The blog post is explicit about the failure mode this
package targets: some models act before they understand the situation,
and some think so long that the world kills them mid-thought. Kradle has
not published an API, and the benchmark is not open for outside
submissions yet. Nothing in this module talks to kradle.ai.

When a submission API exists, the integration point is the loop below,
not the Stonehold simulator. Stonehold is one environment that already
implements it.

    observation = env.observe()                      # world is live
    features = adapter.featurize(observation)        # env-specific
    budget = governor.choose(features)               # env-agnostic
    env.advance(think_ticks(budget))                 # world keeps moving
    action = planner.act(env.observe(), depth(budget))
    env.apply(action)
    governor.update(features, budget, reward)

`ThinkTimeGovernor` is that env-agnostic piece. It only sees a feature
vector, a discrete budget, and a scalar reward.
"""

from __future__ import annotations

from typing import Protocol

from ttg.config import BUDGET_NAMES, BUDGETS
from ttg.governor import LinUCB


class SupportsGovernor(Protocol):
    def choose(self, features: list[float], explore: bool = False) -> int: ...

    def update(self, arm: int, features: list[float], reward: float) -> None: ...


def budget_name(arm: int) -> str:
    return BUDGET_NAMES[arm]


def think_ticks(arm: int) -> int:
    return BUDGETS[BUDGET_NAMES[arm]]["ticks"]


def search_depth(arm: int) -> int:
    return BUDGETS[BUDGET_NAMES[arm]]["depth"]


def make_governor(n_features: int, alpha: float, l2: float) -> LinUCB:
    return LinUCB(n_arms=len(BUDGET_NAMES), n_features=n_features, alpha=alpha, l2=l2)
