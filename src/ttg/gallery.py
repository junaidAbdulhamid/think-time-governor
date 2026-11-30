"""Draw replay frames into PNGs. Used for the README, not for scoring."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

TILE = {
    ".": (47, 107, 58),
    "T": (18, 92, 52),
    "s": (148, 154, 162),
    "L": (226, 86, 18),
    "b": (196, 72, 112),
}
CELL = 26


def _font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_frame(frame: dict, title: str, cell: int = CELL) -> Image.Image:
    rows = frame["grid"]
    height = len(rows)
    width = len(rows[0])
    header = 36
    image = Image.new("RGB", (width * cell + 2, height * cell + header + 2), (24, 28, 27))
    draw = ImageDraw.Draw(image)
    draw.text((8, 8), title, fill=(236, 232, 220), font=_font(16))
    origin_y = header
    for y, row in enumerate(rows):
        for x, char in enumerate(row):
            color = TILE.get(char, (40, 40, 40))
            x0, y0 = 1 + x * cell, origin_y + y * cell
            draw.rectangle([x0, y0, x0 + cell - 2, y0 + cell - 2], fill=color)
    px, py = frame["player"][0], frame["player"][1]
    cx = 1 + px * cell + cell // 2 - 1
    cy = origin_y + py * cell + cell // 2 - 1
    draw.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=(245, 208, 96))
    for zx, zy, _hp in frame["zombies"]:
        x0 = 1 + zx * cell + 4
        y0 = origin_y + zy * cell + 4
        draw.rectangle([x0, y0, x0 + cell - 10, y0 + cell - 10], fill=(88, 122, 62))
    if frame.get("sheltered"):
        draw.rectangle([cx - 11, cy - 11, cx + 11, cy + 11], outline=(245, 208, 96), width=2)
    return image


def write_storyboard(replay: dict, path: Path) -> None:
    frames = replay["frames"]
    picks: list[tuple[str, dict]] = [("Start", frames[0])]
    lava = next((f for f in frames if f.get("phase") == "act" and f.get("budget") == "medium"), None)
    if lava is not None:
        picks.append(("One deeper search at the lava", lava))
    quarry = next((f for f in frames if f["player"][0] >= 15 and f.get("phase") == "act"), None)
    if quarry is not None:
        picks.append(("Fast again beside the zombie", quarry))
    picks.append(("Shelter" if frames[-1].get("sheltered") else "End", frames[-1]))
    images = [draw_frame(frame, title) for title, frame in picks]
    gap = 12
    width = sum(img.width for img in images) + gap * (len(images) + 1)
    height = max(img.height for img in images) + gap * 2
    sheet = Image.new("RGB", (width, height), (17, 20, 19))
    x = gap
    for img in images:
        sheet.paste(img, (x, gap))
        x += img.width + gap
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main() -> None:
    import json

    replay_path = Path("artifacts/replays/seed_1000_governor.json")
    replay = json.loads(replay_path.read_text())
    write_storyboard(replay, Path("artifacts/storyboard.png"))
    print("wrote artifacts/storyboard.png")


if __name__ == "__main__":
    main()
