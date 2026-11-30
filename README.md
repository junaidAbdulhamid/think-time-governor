# Think-time governor

A harness that decides, on every step, whether an agent should act on a reflex or pay for a deeper search. The bill is paid in world time. While the agent thinks, the zombie walks.

This is a response to the failure mode [Kradle](https://www.kradle.ai) reported for [KradleBench](https://blog.kradle.ai/p/announcing-kradlebench-a-dynamic): in a live world, some models lose by acting before they understand the situation, and some lose by thinking so long that the situation kills them. KradleBench is not open, and there is no public API, so the environment here is **Stonehold**, a real-time grid survival world with the same tradeoff. It is not Minecraft, and it is not an official Kradle evaluation. The governor itself does not know about tiles. It only sees which kind of decision this step is. That is the piece that can be pointed at Kradle later.

![Held-out scores](artifacts/score_comparison.png)

## Result

Trained for 40 episodes (seeds 0–39). Frozen. Evaluated on seeds 1000–1023, the same 24 seeds for every method. No paid model. The search is a real depth-limited expansion; the timings below are wall clock on the machine that produced `artifacts/results.json`.

| Method | Mean score | 95% CI | Shelter | Death | Timeout | Mean ticks | Mean health | Expansions / decision | ms / decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Governor | 226.35 | ±0 | 24/24 | 0/24 | 0/24 | 60 | 88 | 7.81 | 0.138 |
| Always fast | 60.6 | ±0 | 0/24 | 0/24 | 24/24 | 240 | 100 | 4.14 | 0.072 |
| Fixed medium | 196.845 | ±1.6654 | 24/24 | 0/24 | 0/24 | 154 | 64 | 131.73 | 1.526 |
| Always slow | 38.6 | ±0 | 0/24 | 0/24 | 24/24 | 240 | 100 | 969.46 | 11.474 |

Governor, always-fast, and always-slow each produced one score on every seed. The ±0 interval is a standard deviation of zero, not a missing error bar. Fixed medium scored 192.77 or 200.92 depending on the map's vertical shift.

What the governor did on those 696 held-out decisions:

- Open ground (624): fast, 100%
- Lava blocks the greedy step (24, one per episode): medium, 100%
- Zombie within 3 tiles (48): fast, 100%

It never spent the slow budget on the test seeds. Slow was pulled 3 times during training and then dropped. Always-slow still loses the comparison, because nine ticks of search per step burns the episode before a shelter exists. Always-fast gathers, crafts a pick, walks into the lava wall, and waits out the deadline. Fixed medium walks around the wall and builds, but it thinks for four ticks next to the zombie and finishes at tick 154 with 64 health. The governor thinks deeply once, at the wall, and swings immediately when the zombie is close, so it finishes at tick 60 with 88 health.

![How episodes end](artifacts/outcomes.png)

![Where the budget goes](artifacts/arm_mix.png)

![Training](artifacts/learning_curve.png)

![Seed 1000, governor](artifacts/storyboard.png)

## Stonehold

21×21 grid. The agent needs 6 wood, a wooden pick, 3 stone, and a shelter before tick 240. A lava fence forces the walk east onto a wall. The gap is one step north of the stone's row, so one-step lookahead sees that step as a mistake and stops. Three-step lookahead sees through the gap. A zombie holds the quarry and only wakes up inside 4 tiles, which is long enough for a 4-tick think to take a hit and short enough that a 1-tick think can still swing.

Budgets, all using the same planner:

| Budget | Search | World ticks charged before the action |
|---|---|---|
| fast | exhaustive lookahead, depth 1 | 1 |
| medium | depth 3 | 4 |
| slow | depth 4 | 9 |

The tick cost is the budget you bought. The expansion counts above are the search that budget actually ran.

## The loop

```text
observe
  -> situation bits (open / lava_blocked / zombie_near)
  -> LinUCB picks a budget
  -> the world idles for that many ticks
  -> if still alive, search to that depth and take the first action
  -> update the bandit
```

LinUCB is the disjoint linear bandit from Li, Chu, Langford, and Schapire (WWW 2010). Each budget has its own model. The features are a one-hot of the situation, so a reward earned in the open does not leak into the lava weight. Reported scores are the unshaped task score (resources, pick, shelter, health, hunger, a deadline penalty, and a speed bonus for sheltering early). The bandit trains on a separate step reward that prices think ticks, a one-tile change in path length, damage, and milestones. A single +120 shelter bonus would otherwise swamp a few ticks of latency. Both definitions are in `src/ttg/harness.py` and `src/ttg/world.py`.

`src/ttg/kradle.py` is the boundary a future Kradle submission would implement: featurize the live observation, let the governor pick a budget, advance the real world for that long, then act. Nothing in this repo calls kradle.ai.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
python -m ttg.experiment
```

`python -m ttg.experiment` retrains, re-evaluates seeds 1000–1023, and rewrites `artifacts/`. The simulator and the bandit are deterministic, so a clean run reproduces the table. `--quick` is a four-episode smoke test and writes to `artifacts/ci/`, which is gitignored.

Replay viewer, seed 1000 for all four methods:

```bash
cd viewer
npm install
npm run dev
```

The dev server listens on port 4179. Yellow circle is the agent, olive square is the zombie, orange is lava, gray is stone.

## Layout

```text
src/ttg/world.py        Stonehold
src/ttg/planner.py      one planner, three depths
src/ttg/governor.py     LinUCB
src/ttg/harness.py      think, then act, then update
src/ttg/experiment.py   train, eval, plots
src/ttg/kradle.py       adapter boundary
artifacts/              this run's scores, charts, replays
viewer/                 playback for seed 1000
```

## License

MIT. Not affiliated with Kradle.
