"""Disjoint LinUCB over discrete think-time budgets.

Each budget has its own linear model of expected step reward given the
context vector. The bonus is the usual confidence term

    mean + alpha * sqrt(x^T A^{-1} x)

so an untried budget in a familiar context stays attractive until the
data says otherwise. At evaluation time the bonus is turned off and the
governor acts greedily on the learned means.

Reference: Li, Chu, Langford, Schapire. A Contextual-Bandit Approach to
Personalized News Article Recommendation. WWW 2010.
"""

from __future__ import annotations

import math

import numpy as np


class LinUCB:
    def __init__(self, n_arms: int, n_features: int, alpha: float = 0.6, l2: float = 1.0):
        if n_arms < 1 or n_features < 1:
            raise ValueError("LinUCB needs at least one arm and one feature")
        self.n_arms = n_arms
        self.n_features = n_features
        self.alpha = float(alpha)
        eye = np.eye(n_features, dtype=np.float64)
        self.A = [l2 * eye.copy() for _ in range(n_arms)]
        self.b = [np.zeros(n_features, dtype=np.float64) for _ in range(n_arms)]
        self.counts = np.zeros(n_arms, dtype=np.int64)

    def choose(self, features: list[float] | np.ndarray, explore: bool = True) -> int:
        x = self._as_x(features)
        scores = [self.score(arm, x, explore=explore) for arm in range(self.n_arms)]
        # numpy.argmax returns the lowest index on a tie, which is what
        # breaks the all-zero start: arm 0 is tried, its uncertainty
        # falls, and the untouched arms win the next two calls.
        return int(np.argmax(scores))

    def score(self, arm: int, features: list[float] | np.ndarray, explore: bool = True) -> float:
        x = self._as_x(features)
        theta = np.linalg.solve(self.A[arm], self.b[arm])
        mean = float(x @ theta)
        if not explore:
            return mean
        solved = np.linalg.solve(self.A[arm], x)
        variance = float(x @ solved)
        return mean + self.alpha * math.sqrt(max(0.0, variance))

    def update(self, arm: int, features: list[float] | np.ndarray, reward: float) -> None:
        x = self._as_x(features)
        self.A[arm] += np.outer(x, x)
        self.b[arm] += float(reward) * x
        self.counts[arm] += 1

    def preferred(self, features: list[float] | np.ndarray) -> int:
        return self.choose(features, explore=False)

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            "A": np.stack(self.A),
            "b": np.stack(self.b),
            "counts": self.counts.copy(),
            "alpha": np.array([self.alpha]),
        }

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        self.A = [state["A"][i].copy() for i in range(self.n_arms)]
        self.b = [state["b"][i].copy() for i in range(self.n_arms)]
        self.counts = state["counts"].copy()

    def _as_x(self, features: list[float] | np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=np.float64)
        if x.shape != (self.n_features,):
            raise ValueError(f"expected {self.n_features} features, got {x.shape}")
        return x
