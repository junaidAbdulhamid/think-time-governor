"""Stonehold, a real-time grid survival world.

The agent has to gather wood, craft a pick, walk around a lava wall,
mine stone, and build a shelter before the deadline. A zombie guards
the stone. Every think tick is a real world tick: hunger falls, and the
zombie walks, while no action is applied.

Y increases south. The map is deterministic for a given seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ttg.config import (
    ATTACK_DAMAGE,
    BERRY,
    BERRY_RESTORE,
    GRASS,
    HEIGHT,
    HUNGER_EVERY,
    HUNGER_START,
    LAVA,
    MAX_TICKS,
    PLAYER_HP,
    SCORE_DEATH,
    SCORE_HEALTH,
    SCORE_HUNGER,
    SCORE_PICK,
    SCORE_SHELTER,
    SCORE_SPEED,
    SCORE_STONE,
    SCORE_TIME,
    SCORE_WOOD,
    STARVE_DAMAGE,
    STONE,
    STONE_FOR_SHELTER,
    TILE_CHAR,
    TREE,
    WIDTH,
    WOOD_FOR_PICK,
    WOOD_FOR_SHELTER,
    ZOMBIE_AGGRO,
    ZOMBIE_DAMAGE,
    ZOMBIE_HP,
)

DELTAS: dict[str, tuple[int, int]] = {
    "move_n": (0, -1),
    "move_e": (1, 0),
    "move_s": (0, 1),
    "move_w": (-1, 0),
}
PATROL = ((1, 0), (0, 1), (-1, 0), (0, -1))


@dataclass
class Zombie:
    x: int
    y: int
    hp: int
    patrol_i: int = 0

    def clone(self) -> Zombie:
        return Zombie(self.x, self.y, self.hp, self.patrol_i)


@dataclass
class World:
    grid: list[bytearray]
    px: int
    py: int
    health: int = PLAYER_HP
    hunger: int = HUNGER_START
    wood: int = 0
    stone: int = 0
    berries: int = 0
    has_pick: bool = False
    sheltered: bool = False
    dead: bool = False
    tick: int = 0
    zombies: list[Zombie] = field(default_factory=list)
    approach: tuple[int, int] = (0, 0)
    gap: tuple[int, int] = (0, 0)
    stone_target: tuple[int, int] = (0, 0)
    seed: int = 0
    w: int = WIDTH
    h: int = HEIGHT

    def clone(self) -> World:
        return World(
            grid=[bytearray(row) for row in self.grid],
            px=self.px,
            py=self.py,
            health=self.health,
            hunger=self.hunger,
            wood=self.wood,
            stone=self.stone,
            berries=self.berries,
            has_pick=self.has_pick,
            sheltered=self.sheltered,
            dead=self.dead,
            tick=self.tick,
            zombies=[z.clone() for z in self.zombies],
            approach=self.approach,
            gap=self.gap,
            stone_target=self.stone_target,
            seed=self.seed,
            w=self.w,
            h=self.h,
        )

    @property
    def done(self) -> bool:
        return self.dead or self.sheltered or self.tick >= MAX_TICKS

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.w and 0 <= y < self.h

    def tile(self, x: int, y: int) -> int:
        return int(self.grid[y][x])

    def set_tile(self, x: int, y: int, tile: int) -> None:
        self.grid[y][x] = tile

    def zombie_at(self, x: int, y: int) -> Zombie | None:
        for zombie in self.zombies:
            if zombie.hp > 0 and zombie.x == x and zombie.y == y:
                return zombie
        return None

    def passable(self, x: int, y: int) -> bool:
        if not self.in_bounds(x, y):
            return False
        tile = self.tile(x, y)
        if tile == LAVA:
            return False
        if tile == STONE and not self.has_pick:
            return False
        if self.zombie_at(x, y) is not None:
            return False
        return True

    def nearest_zombie_dist(self) -> int:
        alive = [z for z in self.zombies if z.hp > 0]
        if not alive:
            return 99
        return min(abs(z.x - self.px) + abs(z.y - self.py) for z in alive)

    def adjacent_zombie(self) -> Zombie | None:
        best: Zombie | None = None
        best_d = 99
        for zombie in self.zombies:
            if zombie.hp <= 0:
                continue
            dist = abs(zombie.x - self.px) + abs(zombie.y - self.py)
            if dist <= 1 and dist < best_d:
                best = zombie
                best_d = dist
        return best

    def idle_tick(self) -> None:
        """Advance the world one tick with no agent action."""
        if self.done:
            return
        self.tick += 1
        if self.tick % HUNGER_EVERY == 0:
            self.hunger = max(0, self.hunger - 1)
            if self.hunger <= 0:
                self.health -= STARVE_DAMAGE
        self._move_zombies()
        self._contact_damage()
        if self.health <= 0:
            self.health = 0
            self.dead = True

    def apply(self, action: str) -> None:
        if self.done:
            return
        if action == "wait":
            pass
        elif action in DELTAS:
            dx, dy = DELTAS[action]
            self._try_move(dx, dy)
        elif action == "attack":
            self._attack()
        elif action == "eat":
            self._eat()
        elif action == "craft_pick":
            self._craft_pick()
        elif action == "build_shelter":
            self._build()
        else:
            raise ValueError(f"unknown action {action}")
        if self.sheltered or self.dead:
            return
        self.idle_tick()

    def observe(self) -> dict:
        """JSON observation. This is the shape a future Kradle adapter would fill."""
        return {
            "env": "stonehold",
            "tick": self.tick,
            "max_ticks": MAX_TICKS,
            "done": self.done,
            "player": {
                "x": self.px,
                "y": self.py,
                "health": self.health,
                "hunger": self.hunger,
            },
            "inventory": {
                "wood": self.wood,
                "stone": self.stone,
                "berries": self.berries,
                "pick": self.has_pick,
            },
            "sheltered": self.sheltered,
            "dead": self.dead,
            "score": task_score(self),
            "zombies": [
                {"x": z.x, "y": z.y, "hp": z.hp} for z in self.zombies if z.hp > 0
            ],
            "grid": self.grid_rows(),
        }

    def grid_rows(self) -> list[str]:
        return [
            "".join(TILE_CHAR[self.grid[y][x]] for x in range(self.w))
            for y in range(self.h)
        ]

    def snapshot(self, **extra: object) -> dict:
        frame = {
            "tick": self.tick,
            "player": [self.px, self.py, self.health, self.hunger],
            "zombies": [[z.x, z.y, z.hp] for z in self.zombies if z.hp > 0],
            "inventory": {
                "wood": self.wood,
                "stone": self.stone,
                "berries": self.berries,
                "pick": self.has_pick,
            },
            "sheltered": self.sheltered,
            "dead": self.dead,
            "score": round(task_score(self), 3),
            "grid": self.grid_rows(),
        }
        frame.update(extra)
        return frame

    def _try_move(self, dx: int, dy: int) -> None:
        nx, ny = self.px + dx, self.py + dy
        if not self.passable(nx, ny):
            return
        self.px, self.py = nx, ny
        tile = self.tile(nx, ny)
        if tile == TREE:
            self.wood += 1
            self.set_tile(nx, ny, GRASS)
        elif tile == BERRY:
            self.berries += 1
            self.set_tile(nx, ny, GRASS)
        elif tile == STONE:
            self.stone += 1
            self.set_tile(nx, ny, GRASS)

    def _attack(self) -> None:
        zombie = self.adjacent_zombie()
        if zombie is None:
            return
        zombie.hp -= ATTACK_DAMAGE
        if zombie.hp <= 0:
            zombie.hp = 0

    def _eat(self) -> None:
        if self.berries <= 0:
            return
        self.berries -= 1
        self.hunger = min(100, self.hunger + BERRY_RESTORE)

    def _craft_pick(self) -> None:
        if self.has_pick or self.wood < WOOD_FOR_PICK:
            return
        self.wood -= WOOD_FOR_PICK
        self.has_pick = True

    def _build(self) -> None:
        if self.sheltered or self.wood < WOOD_FOR_SHELTER or self.stone < STONE_FOR_SHELTER:
            return
        self.wood -= WOOD_FOR_SHELTER
        self.stone -= STONE_FOR_SHELTER
        self.sheltered = True

    def _move_zombies(self) -> None:
        for zombie in self.zombies:
            if zombie.hp <= 0:
                continue
            dist = abs(zombie.x - self.px) + abs(zombie.y - self.py)
            if dist <= 1:
                continue
            if dist <= ZOMBIE_AGGRO:
                self._chase(zombie)

    def _chase(self, zombie: Zombie) -> None:
        best_key: tuple[int, int, int, int] | None = None
        best_xy: tuple[int, int] | None = None
        for dx, dy in PATROL:
            nx, ny = zombie.x + dx, zombie.y + dy
            if not self._zombie_passable(nx, ny, zombie):
                continue
            nd = abs(self.px - nx) + abs(self.py - ny)
            # Prefer the step that most reduces distance. Tie-break toward
            # horizontal, then toward +x/+y, so chases are deterministic.
            key = (nd, 0 if dx != 0 else 1, -dx, -dy)
            if best_key is None or key < best_key:
                best_key = key
                best_xy = (nx, ny)
        if best_xy is None:
            return
        zombie.x, zombie.y = best_xy

    def _zombie_passable(self, x: int, y: int, self_z: Zombie) -> bool:
        if not self.in_bounds(x, y) or self.tile(x, y) == LAVA:
            return False
        if (x, y) == (self.px, self.py):
            return False
        for other in self.zombies:
            if other is self_z or other.hp <= 0:
                continue
            if other.x == x and other.y == y:
                return False
        return True

    def _contact_damage(self) -> None:
        for zombie in self.zombies:
            if zombie.hp <= 0:
                continue
            if abs(zombie.x - self.px) + abs(zombie.y - self.py) <= 1:
                self.health -= ZOMBIE_DAMAGE


def empty_grid() -> list[bytearray]:
    return [bytearray([GRASS]) * WIDTH for _ in range(HEIGHT)]


def generate(seed: int) -> World:
    """Build a solvable map with a lava local-minimum and a guarded quarry.

    The vertical shift and one extra tree depend on the seed. The lava
    notch does not: every seed has the same think-vs-act geometry, moved
    up or down so episodes are not a single memorized coordinate.
    """
    shift = seed % 3
    py = 9 + shift
    world = World(grid=empty_grid(), px=5, py=py, seed=seed)
    # Trees and berries stay south of the lava fence so every seed walks
    # the stone's row into the wall. The notch itself is one step north,
    # which increases Manhattan distance, so one-step search will not take it.
    trees = [
        (2, py),
        (1, py),
        (2, py + 1),
        (3, py + 1),
        (3, py + 2),
        (4, py),
        (1, py + 1),
        (4, py + 1) if seed % 2 == 0 else (2, py + 2),
    ]
    for x, y in trees:
        world.set_tile(x, y, TREE)
    world.set_tile(6, py + 1, BERRY)
    world.set_tile(8, py + 2, BERRY)
    for x in range(0, 10):
        world.set_tile(x, py - 1, LAVA)
    for y in (py, py + 1, py + 2):
        world.set_tile(11, y, LAVA)
    # All three blocks sit on the stone's row. A block on the row below
    # makes Manhattan ties pull the agent onto the lava and back again.
    world.set_tile(15, py, STONE)
    world.set_tile(16, py, STONE)
    world.set_tile(17, py, STONE)
    world.approach = (10, py)
    world.gap = (11, py - 1)
    world.stone_target = (15, py)
    # Holds the quarry until the player is close. A wandering zombie can
    # sit on the gap and turn a solved detour back into a stall.
    world.zombies = [Zombie(18, py, ZOMBIE_HP, patrol_i=0)]
    return world


def task_score(world: World) -> float:
    """Unshaped episode score. Higher is better. Comparable across methods."""
    score = 0.0
    score += SCORE_WOOD * min(world.wood, 6)
    score += SCORE_STONE * min(world.stone, 3)
    if world.has_pick:
        score += SCORE_PICK
    if world.sheltered:
        score += SCORE_SHELTER
        score += SCORE_SPEED * (MAX_TICKS - world.tick)
    score += SCORE_HEALTH * max(world.health, 0)
    score += SCORE_HUNGER * max(world.hunger, 0)
    score -= SCORE_TIME * world.tick
    if world.dead:
        score -= SCORE_DEATH
    return score


def manhattan_target(world: World) -> tuple[int, int]:
    """Greedy subgoal. This uses Manhattan geometry and cannot see around lava."""
    if _needs_wood(world):
        found = _nearest_tile(world, TREE)
        return found if found is not None else (world.px, world.py)
    if not world.has_pick:
        return (world.px, world.py)
    if world.stone < STONE_FOR_SHELTER:
        found = _nearest_tile(world, STONE)
        return found if found is not None else (world.px, world.py)
    return (world.px, world.py)


def _needs_wood(world: World) -> bool:
    needed = 0
    if not world.has_pick:
        needed += WOOD_FOR_PICK
    if not world.sheltered:
        needed += WOOD_FOR_SHELTER
    return world.wood < needed


def _nearest_tile(world: World, tile: int) -> tuple[int, int] | None:
    best: tuple[int, int] | None = None
    best_d = 10**9
    for y in range(world.h):
        row = world.grid[y]
        for x in range(world.w):
            if row[x] != tile:
                continue
            if tile == STONE and not world.has_pick:
                continue
            dist = abs(x - world.px) + abs(y - world.py)
            if dist < best_d:
                best_d = dist
                best = (x, y)
    return best


def bfs_distance(world: World) -> int:
    """Shortest path around lava to the current milestone. Reward shaping only."""
    if world.dead:
        return 999
    if world.sheltered:
        return 0
    if not _needs_wood(world) and not world.has_pick:
        return 0
    if world.has_pick and world.stone >= STONE_FOR_SHELTER and not _needs_wood(world):
        return 0
    goals = _goal_tiles(world)
    if not goals:
        return 0
    if (world.px, world.py) in goals:
        return 0
    return _bfs(world, goals)


def _goal_tiles(world: World) -> set[tuple[int, int]]:
    goals: set[tuple[int, int]] = set()
    if _needs_wood(world) or (not world.has_pick and world.wood < WOOD_FOR_PICK):
        want = TREE
    elif not world.has_pick:
        return set()
    elif world.stone < STONE_FOR_SHELTER:
        want = STONE
    else:
        return set()
    for y in range(world.h):
        row = world.grid[y]
        for x in range(world.w):
            if row[x] == want:
                goals.add((x, y))
    return goals


def _bfs(world: World, goals: set[tuple[int, int]]) -> int:
    from collections import deque

    start = (world.px, world.py)
    queue: deque[tuple[int, int, int]] = deque([(start[0], start[1], 0)])
    seen = {start}
    while queue:
        x, y, dist = queue.popleft()
        for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            nx, ny = x + dx, y + dy
            if (nx, ny) in seen or not world.in_bounds(nx, ny):
                continue
            tile = world.tile(nx, ny)
            if tile == LAVA:
                continue
            seen.add((nx, ny))
            if (nx, ny) in goals:
                return dist + 1
            queue.append((nx, ny, dist + 1))
    return 999


def greedy_step_blocked(world: World) -> bool:
    """True when the Manhattan-improving step is lava or otherwise illegal.

    This is the situation where one-step lookahead stalls and a deeper
    search can walk around the hazard.
    """
    tx, ty = manhattan_target(world)
    here = abs(tx - world.px) + abs(ty - world.py)
    if here == 0:
        return False
    improving_open = False
    improving_blocked = False
    for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
        nx, ny = world.px + dx, world.py + dy
        dist = abs(tx - nx) + abs(ty - ny)
        if dist >= here:
            continue
        if world.passable(nx, ny):
            improving_open = True
        else:
            improving_blocked = True
    return improving_blocked and not improving_open


def outcome_of(world: World) -> str:
    if world.sheltered and not world.dead:
        return "shelter"
    if world.dead:
        return "dead"
    return "timeout"
