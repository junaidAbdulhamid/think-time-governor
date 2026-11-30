"""Train the governor and compare it with three constant budgets.

The held-out seeds are disjoint from the training seeds. Every method
plays the same held-out seeds. The governor is frozen before evaluation:
it does not keep learning on the test episodes.

Run from the repo root:

    python -m ttg.experiment
    python -m ttg.experiment --quick --out artifacts/ci
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ttg.config import (
    BUDGETS,
    EVAL_COUNT,
    EVAL_SEED_START,
    LINUCB_ALPHA,
    LINUCB_L2,
    MAX_TICKS,
    TRAIN_EPISODES,
)
from ttg.features import FEATURE_NAMES
from ttg.harness import (
    EpisodeResult,
    fixed_allocator,
    governor_allocator,
    run_episode,
)
from ttg.kradle import make_governor
from ttg.plotting import (
    mean_ci,
    save_arm_mix,
    save_learning_curve,
    save_outcome_chart,
    save_score_chart,
)


def _result_row(result: EpisodeResult) -> dict:
    return {
        "seed": result.seed,
        "method": result.method,
        "score": round(result.score, 4),
        "outcome": result.outcome,
        "ticks": result.ticks,
        "health": result.health,
        "decisions": result.decisions,
        "think_ticks": result.think_ticks,
        "expansions": result.expansions,
        "wall_clock_ms": round(result.wall_clock_ms, 3),
        "arm_counts": result.arm_counts,
        "mean_expansions_per_decision": round(
            result.expansions / result.decisions, 2
        )
        if result.decisions
        else 0.0,
        "mean_wall_ms_per_decision": round(result.wall_clock_ms / result.decisions, 3)
        if result.decisions
        else 0.0,
    }


def _summarize(results: list[EpisodeResult]) -> dict:
    scores = [r.score for r in results]
    mean, half = mean_ci(scores)
    n = len(results) or 1
    deaths = sum(1 for r in results if r.outcome == "dead")
    shelters = sum(1 for r in results if r.outcome == "shelter")
    timeouts = sum(1 for r in results if r.outcome == "timeout")
    decisions = sum(r.decisions for r in results) or 1
    return {
        "n": len(results),
        "mean_score": round(mean, 4),
        "ci95_halfwidth": round(half, 4),
        "std_score": round(float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0, 4),
        "min_score": round(min(scores), 4) if scores else 0.0,
        "max_score": round(max(scores), 4) if scores else 0.0,
        "shelter_rate": round(shelters / n, 4),
        "death_rate": round(deaths / n, 4),
        "timeout_rate": round(timeouts / n, 4),
        "mean_ticks": round(sum(r.ticks for r in results) / n, 2),
        "mean_health": round(sum(r.health for r in results) / n, 2),
        "mean_think_ticks_per_decision": round(
            sum(r.think_ticks for r in results) / decisions, 3
        ),
        "mean_expansions_per_decision": round(
            sum(r.expansions for r in results) / decisions, 2
        ),
        "mean_wall_ms_per_decision": round(
            sum(r.wall_clock_ms for r in results) / decisions, 3
        ),
        "episodes": [_result_row(r) for r in results],
    }


def _merge_context(results: list[EpisodeResult]) -> dict[str, dict[str, int]]:
    merged: dict[str, dict[str, int]] = {}
    for result in results:
        for label, counts in result.context_arms.items():
            bucket = merged.setdefault(label, {})
            for arm, count in counts.items():
                bucket[arm] = bucket.get(arm, 0) + count
    return merged


def _trace(seed: int, method: str, allocator) -> None:
    result, payload = run_episode(seed, allocator, train=False, record=True)
    assert payload is not None
    print(
        f"\n== {method} seed {seed} -> {result.outcome} "
        f"score {result.score:.1f} ticks {result.ticks} hp {result.health} =="
    )
    shown = 0
    for decision in payload["decisions"]:
        if shown < 18 or decision["label"] != "open" or shown % 7 == 0:
            print(
                f"  t={decision['tick']:3d} {decision['budget']:6s} "
                f"{(decision['action'] or '-'):14s} {decision['label']:13s} "
                f"@({decision['x']},{decision['y']}) exp={decision['expansions']}"
            )
        shown += 1
    print(f"  decisions {result.decisions} think_ticks {result.think_ticks}")


def run_evaluation(
    out_dir: Path,
    train_episodes: int,
    eval_seeds: list[int],
    trace: bool = False,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    replay_dir = out_dir / "replays"
    replay_dir.mkdir(exist_ok=True)

    governor = make_governor(len(FEATURE_NAMES), alpha=LINUCB_ALPHA, l2=LINUCB_L2)
    train_alloc = governor_allocator(governor)
    history: list[dict] = []
    t0 = time.perf_counter()
    for episode, seed in enumerate(range(train_episodes)):
        result, _ = run_episode(seed, train_alloc, train=True, record=False)
        history.append(
            {
                "episode": episode + 1,
                "seed": seed,
                "score": round(result.score, 4),
                "outcome": result.outcome,
                "ticks": result.ticks,
                "arm_counts": result.arm_counts,
            }
        )
        if (episode + 1) % 5 == 0 or episode == 0:
            print(
                f"train {episode + 1:3d}/{train_episodes} "
                f"seed {seed:3d} {result.outcome:8s} score {result.score:7.1f} "
                f"arms {result.arm_counts}",
                flush=True,
            )
    train_seconds = time.perf_counter() - t0
    np.savez(out_dir / "governor.npz", **governor.state_dict())

    methods = {
        "governor": governor_allocator(governor),
        "fast": fixed_allocator("fast"),
        "medium": fixed_allocator("medium"),
        "slow": fixed_allocator("slow"),
    }
    if trace:
        probe = eval_seeds[0]
        _trace(probe, "fast", fixed_allocator("fast"))
        _trace(probe, "medium", fixed_allocator("medium"))
        _trace(probe, "slow", fixed_allocator("slow"))
        _trace(probe, "governor", governor_allocator(governor))

    by_method: dict[str, list[EpisodeResult]] = {name: [] for name in methods}
    # Replays: the first eval seed, the middle seed, and the last seed.
    replay_seeds = {eval_seeds[0], eval_seeds[len(eval_seeds) // 2], eval_seeds[-1]}
    eval_started = time.perf_counter()
    for seed in eval_seeds:
        for name, allocator in methods.items():
            record = seed in replay_seeds
            result, payload = run_episode(seed, allocator, train=False, record=record)
            by_method[name].append(result)
            if payload is not None:
                path = replay_dir / f"seed_{seed}_{name}.json"
                path.write_text(json.dumps(payload))
                print(f"replay {path.name} {result.outcome} {result.score:.1f}", flush=True)
        print(
            "eval seed "
            + str(seed)
            + " "
            + " ".join(
                f"{name[0]}={by_method[name][-1].score:.0f}/{by_method[name][-1].outcome[0]}"
                for name in methods
            ),
            flush=True,
        )
    eval_seconds = time.perf_counter() - eval_started

    method_summary = {name: _summarize(rows) for name, rows in by_method.items()}
    summary = {
        "environment": "Stonehold",
        "env_kind": "kradlebench-stand-in",
        "description": (
            "Real-time grid survival. Think budgets consume world ticks "
            "before a depth-limited search returns an action. Not Minecraft "
            "and not an official KradleBench run."
        ),
        "max_ticks": MAX_TICKS,
        "budgets": BUDGETS,
        "features": list(FEATURE_NAMES),
        "linucb_alpha": LINUCB_ALPHA,
        "train_episodes": train_episodes,
        "train_seeds": list(range(train_episodes)),
        "eval_seeds": list(eval_seeds),
        "train_seconds": round(train_seconds, 2),
        "eval_seconds": round(eval_seconds, 2),
        "governor_pulls": {
            name: int(governor.counts[i]) for i, name in enumerate(("fast", "medium", "slow"))
        },
        "methods": method_summary,
        "governor_context_mix": _merge_context(by_method["governor"]),
        "training_history": history,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2))
    _publish_viewer(out_dir)
    save_score_chart(summary, out_dir / "score_comparison.png")
    save_outcome_chart(summary, out_dir / "outcomes.png")
    save_learning_curve(history, out_dir / "learning_curve.png")
    save_arm_mix(summary, out_dir / "arm_mix.png")
    _write_table(summary, out_dir / "summary.md")
    print("\n" + (out_dir / "summary.md").read_text())
    return summary


def _publish_viewer(out_dir: Path) -> None:
    """Copy the seed-1000 replays into the Vite app, if that app is present."""
    public = Path("viewer/public")
    if not public.exists() or out_dir.name == "ci":
        return
    replay_out = public / "replays"
    replay_out.mkdir(parents=True, exist_ok=True)
    for path in (out_dir / "replays").glob("seed_1000_*.json"):
        (replay_out / path.name).write_bytes(path.read_bytes())
    (public / "results.json").write_bytes((out_dir / "results.json").read_bytes())


def _write_table(summary: dict, path: Path) -> None:
    lines = [
        "| Method | Mean score | 95% CI | Shelter | Death | Timeout | Mean ticks | Mean health | Expansions/decision | ms/decision |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("governor", "fast", "medium", "slow"):
        row = summary["methods"][name]
        lines.append(
            "| {name} | {mean:.1f} | ±{ci:.1f} | {sh:.0%} | {dead:.0%} | {to:.0%} | {ticks:.0f} | {hp:.0f} | {exp:.0f} | {ms:.2f} |".format(
                name=name,
                mean=row["mean_score"],
                ci=row["ci95_halfwidth"],
                sh=row["shelter_rate"],
                dead=row["death_rate"],
                to=row["timeout_rate"],
                ticks=row["mean_ticks"],
                hp=row["mean_health"],
                exp=row["mean_expansions_per_decision"],
                ms=row["mean_wall_ms_per_decision"],
            )
        )
    lines.append("")
    lines.append("Context mix (governor, eval decisions):")
    lines.append("")
    for label, counts in summary["governor_context_mix"].items():
        total = sum(counts.values()) or 1
        parts = ", ".join(
            f"{arm} {counts.get(arm, 0) / total:.0%}" for arm in ("fast", "medium", "slow")
        )
        lines.append(f"- {label} (n={sum(counts.values())}): {parts}")
    path.write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate the think-time governor on Stonehold")
    parser.add_argument("--train-episodes", type=int, default=TRAIN_EPISODES)
    parser.add_argument("--eval-count", type=int, default=EVAL_COUNT)
    parser.add_argument("--eval-seed-start", type=int, default=EVAL_SEED_START)
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--quick", action="store_true", help="Tiny run for CI. Does not replace artifacts/.")
    parser.add_argument("--trace", action="store_true", help="Print a decision trace for the first eval seed")
    args = parser.parse_args(argv)
    train_episodes = args.train_episodes
    eval_count = args.eval_count
    seed_start = args.eval_seed_start
    out = args.out
    if args.quick:
        train_episodes = min(train_episodes, 4)
        eval_count = min(eval_count, 2)
        if args.out == Path("artifacts"):
            out = Path("artifacts/ci")
    eval_seeds = list(range(seed_start, seed_start + eval_count))
    run_evaluation(out, train_episodes, eval_seeds, trace=args.trace)


if __name__ == "__main__":
    main()
