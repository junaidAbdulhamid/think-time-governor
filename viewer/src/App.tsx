import { useEffect, useMemo, useRef, useState } from "react";

type Frame = {
  tick: number;
  player: [number, number, number, number];
  zombies: [number, number, number][];
  inventory: { wood: number; stone: number; berries: number; pick: boolean };
  sheltered: boolean;
  dead: boolean;
  score: number;
  grid: string[];
  phase?: string;
  budget?: string | null;
  action?: string | null;
};

type Replay = {
  seed: number;
  method: string;
  outcome: string;
  score: number;
  ticks: number;
  health: number;
  width: number;
  height: number;
  frames: Frame[];
};

type Summary = {
  methods: Record<
    string,
    { mean_score: number; shelter_rate: number; mean_ticks: number; mean_health: number }
  >;
};

const METHODS = [
  { id: "governor", label: "Governor" },
  { id: "fast", label: "Always fast" },
  { id: "medium", label: "Fixed medium" },
  { id: "slow", label: "Always slow" },
] as const;

const TILE: Record<string, string> = {
  ".": "#2f6b3a",
  T: "#145c32",
  s: "#949aa3",
  L: "#e25612",
  b: "#c44870",
};

function draw(canvas: HTMLCanvasElement, frame: Frame) {
  const cell = 28;
  const rows = frame.grid;
  const width = rows[0].length;
  const height = rows.length;
  canvas.width = width * cell;
  canvas.height = height * cell;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      ctx.fillStyle = TILE[rows[y][x]] ?? "#222";
      ctx.fillRect(x * cell + 1, y * cell + 1, cell - 2, cell - 2);
    }
  }
  const [px, py] = frame.player;
  ctx.fillStyle = "#f5d060";
  ctx.beginPath();
  ctx.arc(px * cell + cell / 2, py * cell + cell / 2, 8, 0, Math.PI * 2);
  ctx.fill();
  if (frame.sheltered) {
    ctx.strokeStyle = "#f5d060";
    ctx.lineWidth = 2;
    ctx.strokeRect(px * cell + 4, py * cell + 4, cell - 8, cell - 8);
  }
  ctx.fillStyle = "#587a3e";
  for (const [zx, zy] of frame.zombies) {
    ctx.fillRect(zx * cell + 6, zy * cell + 6, cell - 12, cell - 12);
  }
}

export default function App() {
  const [method, setMethod] = useState<(typeof METHODS)[number]["id"]>("governor");
  const [replay, setReplay] = useState<Replay | null>(null);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [frameIndex, setFrameIndex] = useState(0);
  const [playing, setPlaying] = useState(true);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetch("/results.json")
      .then((response) => {
        if (!response.ok) throw new Error(`results.json ${response.status}`);
        return response.json();
      })
      .then((data: Summary) => {
        if (!cancelled) setSummary(data);
      })
      .catch((reason: unknown) => {
        if (!cancelled) setError(reason instanceof Error ? reason.message : "Could not load results");
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    setReplay(null);
    setError(null);
    setFrameIndex(0);
    fetch(`/replays/seed_1000_${method}.json`)
      .then((response) => {
        if (!response.ok) throw new Error(`replay ${response.status}`);
        return response.json();
      })
      .then((data: Replay) => {
        if (!cancelled) setReplay(data);
      })
      .catch((reason: unknown) => {
        if (!cancelled) setError(reason instanceof Error ? reason.message : "Could not load replay");
      });
    return () => {
      cancelled = true;
    };
  }, [method]);

  useEffect(() => {
    if (!playing || !replay) return;
    const timer = window.setInterval(() => {
      setFrameIndex((current) => (current + 1) % replay.frames.length);
    }, 140);
    return () => window.clearInterval(timer);
  }, [playing, replay]);

  const frame = replay?.frames[frameIndex];

  useEffect(() => {
    if (frame && canvasRef.current) draw(canvasRef.current, frame);
  }, [frame]);

  const caption = useMemo(() => {
    if (!frame) return "";
    if (frame.sheltered) return "Shelter built";
    if (frame.dead) return "Died while the world kept moving";
    if (frame.phase === "think") return `Thinking (${frame.budget})`;
    if (frame.action) return frame.action.replaceAll("_", " ");
    return "Start";
  }, [frame]);

  return (
    <main className="app">
      <p className="kicker">Stonehold replay · seed 1000</p>
      <h1>Think, then the world has already moved.</h1>
      <p className="lede">
        Stonehold is a real-time grid stand-in for KradleBench. The governor chooses a
        think budget before every action. Fast is one-step lookahead. Medium looks three
        steps ahead and spends four world ticks. Slow looks four steps ahead and spends
        nine. Lava keeps burning the clock either way.
      </p>

      <div className="methods">
        {METHODS.map((item) => (
          <button
            key={item.id}
            className={method === item.id ? "active" : ""}
            onClick={() => setMethod(item.id)}
            type="button"
          >
            {item.label}
          </button>
        ))}
      </div>

      {error && <p className="status">Could not load this replay. {error}</p>}
      {!error && !replay && <p className="status">Loading the seed-1000 replay…</p>}

      {replay && frame && (
        <section className="stage">
          <div>
            <canvas ref={canvasRef} aria-label="Stonehold grid" />
            <div className="transport">
              <button type="button" onClick={() => setPlaying((value) => !value)}>
                {playing ? "Pause" : "Play"}
              </button>
              <button
                type="button"
                onClick={() => {
                  setPlaying(false);
                  setFrameIndex((current) => Math.max(0, current - 1));
                }}
              >
                Back
              </button>
              <button
                type="button"
                onClick={() => {
                  setPlaying(false);
                  setFrameIndex((current) => Math.min(replay.frames.length - 1, current + 1));
                }}
              >
                Step
              </button>
              <input
                aria-label="Replay position"
                type="range"
                min={0}
                max={replay.frames.length - 1}
                value={frameIndex}
                onChange={(event) => {
                  setPlaying(false);
                  setFrameIndex(Number(event.target.value));
                }}
              />
            </div>
          </div>
          <aside className="panel">
            <h2>{caption}</h2>
            <div className="stat"><span>Episode outcome</span><span>{replay.outcome}</span></div>
            <div className="stat"><span>Tick</span><span>{frame.tick}</span></div>
            <div className="stat">
              <span>Budget</span>
              <span className="budget">{frame.budget ?? "—"}</span>
            </div>
            <div className="stat"><span>Health</span><span>{frame.player[2]}</span></div>
            <div className="stat"><span>Hunger</span><span>{frame.player[3]}</span></div>
            <div className="stat"><span>Wood / stone</span><span>{frame.inventory.wood} / {frame.inventory.stone}</span></div>
            <div className="stat"><span>Pick</span><span>{frame.inventory.pick ? "yes" : "no"}</span></div>
            <div className="stat"><span>Score so far</span><span>{frame.score.toFixed(1)}</span></div>
            <div className="stat"><span>This seed</span><span>{replay.score.toFixed(1)}</span></div>
          </aside>
        </section>
      )}

      {summary && (
        <section className="scores" aria-label="Held-out means">
          <p className="scores-note">Mean on seeds 1000–1023. The panel is seed 1000 only, so its score can differ.</p>
          {METHODS.map((item) => {
            const row = summary.methods[item.id];
            if (!row) return null;
            return (
              <article key={item.id}>
                <div className="name">{item.label}</div>
                <strong>{row.mean_score.toFixed(1)}</strong>
                <div>{Math.round(row.shelter_rate * 100)}% sheltered · {Math.round(row.mean_ticks)} ticks</div>
              </article>
            );
          })}
        </section>
      )}
    </main>
  );
}
