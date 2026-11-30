"""Charts from a finished evaluation. No numbers are hardcoded."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHOD_ORDER = ("governor", "fast", "medium", "slow")
METHOD_LABEL = {
    "governor": "Governor",
    "fast": "Always fast",
    "medium": "Fixed medium",
    "slow": "Always slow",
}
METHOD_COLOR = {
    "governor": "#0f766e",
    "fast": "#d97706",
    "medium": "#2563eb",
    "slow": "#7c3aed",
}


def _ordered(summary: dict) -> list[str]:
    present = set(summary["methods"])
    return [name for name in METHOD_ORDER if name in present]


def save_score_chart(summary: dict, path: Path) -> None:
    names = _ordered(summary)
    means = [summary["methods"][n]["mean_score"] for n in names]
    halves = [summary["methods"][n]["ci95_halfwidth"] for n in names]
    labels = [METHOD_LABEL[n] for n in names]
    colors = [METHOD_COLOR[n] for n in names]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=140)
    xpos = np.arange(len(names))
    ax.bar(xpos, means, color=colors, width=0.72, zorder=2)
    ax.errorbar(
        xpos,
        means,
        yerr=halves,
        fmt="none",
        ecolor="#1f2937",
        elinewidth=1.2,
        capsize=4,
        zorder=3,
    )
    ax.set_xticks(xpos, labels)
    ax.set_ylabel("Mean episode score")
    ax.set_title("Stonehold held-out score  ·  95% CI")
    ax.axhline(0, color="#9ca3af", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e5e7eb", zorder=0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_outcome_chart(summary: dict, path: Path) -> None:
    names = _ordered(summary)
    labels = [METHOD_LABEL[n] for n in names]
    shelter = [100 * summary["methods"][n]["shelter_rate"] for n in names]
    dead = [100 * summary["methods"][n]["death_rate"] for n in names]
    timeout = [100 * summary["methods"][n]["timeout_rate"] for n in names]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=140)
    xpos = np.arange(len(names))
    width = 0.24
    ax.bar(xpos - width, shelter, width, label="Shelter", color="#0f766e")
    ax.bar(xpos, timeout, width, label="Timeout", color="#d97706")
    ax.bar(xpos + width, dead, width, label="Death", color="#b91c1c")
    ax.set_xticks(xpos, labels)
    ax.set_ylabel("Episodes (%)")
    ax.set_ylim(0, 100)
    ax.set_title("How episodes end")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e5e7eb", zorder=0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_learning_curve(history: list[dict], path: Path) -> None:
    scores = [row["score"] for row in history]
    if not scores:
        return
    window = max(1, min(5, len(scores)))
    kernel = np.ones(window) / window
    smooth = np.convolve(scores, kernel, mode="valid")
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=140)
    ax.plot(range(1, len(scores) + 1), scores, color="#99f6e4", linewidth=1.0, label="Episode score")
    offset = window - 1
    ax.plot(
        range(1 + offset, len(scores) + 1),
        smooth,
        color="#0f766e",
        linewidth=2.2,
        label=f"{window}-episode mean",
    )
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Unshaped score")
    ax.set_title("Governor training on Stonehold")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color="#e5e7eb")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_arm_mix(summary: dict, path: Path) -> None:
    mix = summary.get("governor_context_mix") or {}
    labels = [key for key in ("open", "lava_blocked", "zombie_near") if key in mix]
    if not labels:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=140)
    xpos = np.arange(len(labels))
    bottoms = np.zeros(len(labels))
    for budget, color in (
        ("fast", METHOD_COLOR["fast"]),
        ("medium", METHOD_COLOR["medium"]),
        ("slow", METHOD_COLOR["slow"]),
    ):
        heights = []
        for key in labels:
            total = sum(mix[key].values()) or 1
            heights.append(100.0 * mix[key].get(budget, 0) / total)
        ax.bar(xpos, heights, bottom=bottoms, color=color, width=0.62, label=budget)
        bottoms = bottoms + np.array(heights)
    pretty = {
        "open": "Open ground",
        "lava_blocked": "Lava blocks the greedy step",
        "zombie_near": "Zombie within 3 tiles",
    }
    ax.set_xticks(xpos, [pretty[key] for key in labels])
    ax.set_ylabel("Decisions during eval (%)")
    ax.set_ylim(0, 100)
    ax.set_title("What the governor chooses, by situation")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def mean_ci(values: list[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mean = sum(values) / n
    if n < 2:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    half = 1.96 * math.sqrt(var) / math.sqrt(n)
    return mean, half
