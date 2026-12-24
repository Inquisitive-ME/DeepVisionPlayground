"""Pills on a counting tray, seen from above: a problem where a good score can hide that every count is wrong.

    python -m data.pill_images --count 24 --out runs/pills

Every scene has real heights (in px), so the shadows of pills, tray rim and bottle cap come from the light, and fall on
other pills, too. Two files are written next to the images:

- ``labels.json`` holds what a person would label: a box and its center for every pill, and nothing else. The box goes
  around the part you can see.
- ``hidden.json`` holds everything that is not in the labels: the light, what is not a pill, and for each pill, in the
  order of the labels, how much is covered or in shadow, how far the rim is, and whether it is the wrong kind. No
  training may read it. It is there to check afterwards whether a search for the reason behind the mistakes found the
  right one.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

FINE = 2  # drawn this many times larger, then averaged down
WHITE, CREAM = (244, 243, 238), (238, 228, 204)
PILL_COLORS = (WHITE, WHITE, WHITE, CREAM, (246, 222, 130), (244, 178, 132), (240, 176, 190), (160, 196, 228),
               (170, 212, 170), (196, 92, 76), (214, 150, 60))
TRAY_COLORS = (58, 112, 176), (60, 140, 110), (206, 210, 212), (70, 74, 80), (170, 186, 198)
TABLE_COLORS = (150, 128, 104), (190, 190, 186), (92, 84, 78), (214, 206, 192)
CAP_COLORS = (240, 240, 238), (236, 236, 230), (60, 100, 170), (190, 60, 50)


@dataclass(frozen=True)
class PillConfig:
    """How often things happen, and in which range. Ranges are drawn evenly, one value per image."""
    image_size: int = 512
    num_pills: tuple[int, int] = (20, 120)
    oval_chance: float = 0.2
    capsule_chance: float = 0.2  # the rest are round tablets
    on_top: tuple[float, float] = (0.0, 0.08)  # share of the pills that lie on others; more in a full tray
    min_visible: float = 0.5  # no pill is covered more than this leaves
    wrong_pill_chance: float = 0.15  # one pill of another kind among them
    cap_chance: float = 0.25  # a bottle cap
    canister_chance: float = 0.1  # the small white cylinder that keeps the bottle dry
    light_elevation: tuple[float, float] = (25.0, 75.0)  # degrees above the tray: a low light makes long shadows
    shadow_strength: tuple[float, float] = (0.3, 1.0)  # share of the direct light that a shadow takes away
    noise: float = 2.0


@dataclass(frozen=True)
class Kind:
    """One kind of pill. ``half_length`` is what it is longer than wide, on each side of the middle."""
    shape: str  # round | oval | capsule
    radius: float
    half_length: float
    height: float
    colors: tuple[tuple[int, int, int], tuple[int, int, int]]
    line: bool  # a line to break it in two, on one of its sides


@dataclass
class Scene:
    """What every pixel of the fine image shows: its height, color, slope, gloss, and which object it belongs to."""
    height: np.ndarray
    color: np.ndarray
    slope: np.ndarray
    gloss: np.ndarray
    owner: np.ndarray  # -1 for tray and table, then the pills, then what is not a pill


def a_kind(rng: np.random.Generator, cfg: PillConfig) -> Kind:
    color = PILL_COLORS[rng.integers(len(PILL_COLORS))]
    pick = rng.random()
    if pick < cfg.capsule_chance:
        radius = rng.uniform(9, 12)
        other = PILL_COLORS[rng.integers(len(PILL_COLORS))] if rng.random() < 0.7 else color
        return Kind("capsule", radius, radius * rng.uniform(1.4, 2.0), 2 * radius, (color, other), False)
    if pick < cfg.capsule_chance + cfg.oval_chance:
        radius = rng.uniform(9, 13)
        return Kind("oval", radius, radius * rng.uniform(0.6, 1.2), radius * 0.9, (color, color), rng.random() < 0.5)
    radius = rng.uniform(10, 17)
    return Kind("round", radius, 0, radius * rng.uniform(0.5, 0.8), (color, color), rng.random() < 0.5)


def another_kind(rng: np.random.Generator, cfg: PillConfig, kind: Kind) -> Kind:
    """The wrong pill: half of the time it only has another size or color."""
    if rng.random() < 0.5:
        return a_kind(rng, cfg)
    if rng.random() < 0.5:
        s = rng.choice([0.8, 1.25])
        return replace(kind, radius=s * kind.radius, half_length=s * kind.half_length, height=s * kind.height)
    color = PILL_COLORS[rng.integers(3, len(PILL_COLORS))]
    return replace(kind, colors=(color, color))


def settle(centers: np.ndarray, angles: np.ndarray, kinds: list[Kind], walls: np.ndarray, others: list[Any],
           steps: int = 120) -> np.ndarray:
    """Push pills apart until they touch at most. A long pill counts as three discs in a row."""
    along = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    half, radius = np.array([k.half_length for k in kinds]), np.array([k.radius for k in kinds])
    discs = np.stack([-half, 0 * half, half], axis=1)[:, :, None] * along[:, None]
    size, owner = np.repeat(radius, 3), np.repeat(np.arange(len(kinds)), 3)
    shares = np.where(np.tile([False, True, False], len(kinds)) | (np.repeat(half, 3) > 0), 1.0, 0.0)
    for _ in range(steps):
        at = (centers[:, None] + discs).reshape(-1, 2)
        apart = at[:, None] - at[None]
        distance = np.linalg.norm(apart, axis=2) + 1e-6
        deep = np.clip(size[:, None] + size[None] - distance, 0, None) * (owner[:, None] != owner[None])
        push = (apart / distance[:, :, None] * (deep * shares[:, None] * shares[None])[:, :, None]).sum(axis=1) / 2
        for x, y, r in others:
            away = at - (x, y)
            far = np.linalg.norm(away, axis=1) + 1e-6
            push += away / far[:, None] * np.clip(size + r - far, 0, None)[:, None]
        push += np.clip(walls[:2] + size[:, None] - at, 0, None) - np.clip(at + size[:, None] - walls[2:], 0, None)
        push = push.reshape(-1, 3, 2)
        pushed = np.maximum((push != 0).any(axis=2).sum(axis=1), 1)
        centers = centers + np.clip(push.sum(axis=1) / pushed[:, None], -6, 6)
    return centers


def patch(scene: Scene, x: float, y: float, reach: float) -> tuple[tuple[slice, slice], np.ndarray, np.ndarray]:
    """The part of the fine image within ``reach`` px of a place, and every pixel's distance from it in px."""
    side = scene.height.shape[0]
    x0, x1 = (int(np.clip(v * FINE, 0, side)) for v in (x - reach, x + reach + 1))
    y0, y1 = (int(np.clip(v * FINE, 0, side)) for v in (y - reach, y + reach + 1))
    rows, cols = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    return (slice(y0, y1), slice(x0, x1)), (cols + 0.5) / FINE - x, (rows + 0.5) / FINE - y


def put(scene: Scene, where: tuple[slice, slice], inside: np.ndarray, height: np.ndarray, color: np.ndarray,
        gloss: float, owner: int) -> None:
    slope = np.stack(np.gradient(height, 1 / FINE), axis=2)[:, :, ::-1]  # (along x, along y)
    for whole, new in ((scene.height, height), (scene.color, color), (scene.slope, slope)):
        whole[where][inside] = new[inside]
    scene.gloss[where][inside], scene.owner[where][inside] = gloss, owner


def pill_patch(scene: Scene, kind: Kind, x: float, y: float, angle: float, line_up: bool) -> Any:
    """Where a pill is, its height above what it lies on, and its color."""
    where, dx, dy = patch(scene, x, y, kind.radius + kind.half_length + 2)
    u, v = dx * np.cos(angle) + dy * np.sin(angle), dy * np.cos(angle) - dx * np.sin(angle)
    if kind.shape == "capsule":
        edge = np.hypot(np.clip(np.abs(u) - kind.half_length, 0, None), v) / kind.radius
        height = kind.radius * (1 + np.sqrt(np.clip(1 - np.minimum(edge, 0.99) ** 2, 0, None)))
        height += 0.6 / (1 + np.exp(-3 * u))  # one half is pushed over the other
    else:
        edge = np.hypot(u / (kind.radius + kind.half_length), v / kind.radius)
        capped = np.minimum(edge, 0.99)
        bevel = np.sqrt(1 - (np.clip(capped - 0.75, 0, None) / 0.25) ** 2)
        height = kind.height * (0.55 + 0.25 * bevel + 0.2 * (1 - capped ** 2))
        if kind.line and line_up:
            height = height - 0.14 * kind.height * np.exp(-(u / 0.9) ** 2)
    color = np.where(u[:, :, None] < 0, *np.array(kind.colors, np.float32)[:, None, None])
    return where, edge < 1, height.astype(np.float32), color


def place(scene: Scene, where: tuple[slice, slice], inside: np.ndarray, height: np.ndarray, color: np.ndarray,
          kind: Kind, owner: int, whole: np.ndarray, seen: np.ndarray, walls: np.ndarray, cfg: PillConfig) -> bool:
    """Put a pill down, on top of others if need be, unless it would hide too much of one or lie on something else.
    ``whole`` and ``seen`` count the pixels of every pill, all of them and those that are not covered."""
    ys, xs = inside.nonzero()
    if not len(xs):
        return False
    x, y = (xs + where[1].start) / FINE, (ys + where[0].start) / FINE
    if x.min() < walls[0] or y.min() < walls[1] or x.max() > walls[2] or y.max() > walls[3]:
        return False
    under = scene.owner[where][inside]
    if (under >= len(whole)).any():
        return False
    hidden = np.bincount(under[under >= 0], minlength=len(whole))
    if (seen - hidden < cfg.min_visible * whole)[hidden > 0].any():
        return False
    base = 0.8 * float(np.percentile(scene.height[where][inside], 90)) if hidden.sum() > 0.05 * len(under) else 0.0
    put(scene, where, inside, height + base, color, 0.5 if kind.shape == "capsule" else 0.2, owner)
    seen -= hidden
    whole[owner] = seen[owner] = len(under)
    return True


def background(rng: np.random.Generator, cfg: PillConfig) -> tuple[Scene, np.ndarray]:
    """The table, and on it the tray with its rim. Also the inside of the tray: left, top, right, bottom."""
    size = cfg.image_size
    side = size * FINE
    walls = np.array([0, 0, size, size]) + np.array([1, 1, -1, -1]) * rng.uniform(14, 60, 4)  # all of it is in view
    rows, cols = (np.mgrid[:side, :side].astype(np.float32) + 0.5) / FINE
    middle, half, corner = (walls[:2] + walls[2:]) / 2, (walls[2:] - walls[:2]) / 2, rng.uniform(12, 40)
    qx, qy = np.abs(cols - middle[0]) - half[0] + corner, np.abs(rows - middle[1]) - half[1] + corner
    outside = np.hypot(np.clip(qx, 0, None), np.clip(qy, 0, None)) + np.minimum(np.maximum(qx, qy), 0) - corner
    width, rim = rng.uniform(6, 11), rng.uniform(8, 18)
    height = rim * np.sqrt(np.clip(1 - ((outside - width / 2) / (width / 2)) ** 2, 0, None))
    tray, table = (np.array(c[rng.integers(len(c))], np.float32) + rng.uniform(-14, 14, 3)
                   for c in (TRAY_COLORS, TABLE_COLORS))
    grain = cv2.resize(rng.normal(0, 1, (size, size)).astype(np.float32), (side, side), interpolation=cv2.INTER_LINEAR)
    color = np.where((outside < width)[:, :, None], tray, table) + grain[:, :, None] * rng.uniform(0, 3)
    scene = Scene(height.astype(np.float32), color.astype(np.float32),
                  np.stack(np.gradient(height, 1 / FINE), axis=2)[:, :, ::-1].astype(np.float32),
                  np.full((side, side), 0.1, np.float32), np.full((side, side), -1, np.int16))
    return scene, walls


def not_pills(rng: np.random.Generator, cfg: PillConfig, walls: np.ndarray) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for name, chance, radius, tall in (("cap", cfg.cap_chance, (28, 52), (0.5, 0.8)),
                                       ("canister", cfg.canister_chance, (17, 23), (1.0, 1.8))):
        if rng.random() < chance:
            r = rng.uniform(*radius)
            for _ in range(20):
                x, y = rng.uniform(walls[:2] + r, walls[2:] - r)
                if all(np.hypot(x - o["x"], y - o["y"]) > r + o["radius"] + 4 for o in found):
                    colors = CAP_COLORS if name == "cap" else (WHITE,)
                    found.append({"what": name, "x": x, "y": y, "radius": r, "height": r * rng.uniform(*tall),
                                  "color": colors[rng.integers(len(colors))]})
                    break
    return found


def draw_round_thing(scene: Scene, thing: dict[str, Any], owner: int) -> None:
    r = thing["radius"]
    where, dx, dy = patch(scene, thing["x"], thing["y"], r + 2)
    far, turn = np.hypot(dx, dy), np.arctan2(dy, dx)
    height = np.full_like(far, thing["height"]) - 3 * np.clip((far - 0.93 * r) / (0.07 * r), 0, 1) ** 2
    if thing["what"] == "cap":
        height += 1.2 * np.exp(-((far - 0.78 * r) / 1.2) ** 2)
        height += 0.8 * np.cos(turn * round(r * 1.3)) * (far > 0.9 * r)  # the grip around the edge
    else:
        height -= 1.5 * np.exp(-((far - 0.7 * r) / 1.0) ** 2)
    color = np.broadcast_to(np.array(thing["color"], np.float32), (*far.shape, 3))
    put(scene, where, far < r, height, color, 0.35, owner)


def shadows(height: np.ndarray, azimuth: float, elevation: float, softness: float) -> np.ndarray:
    """How much of the light is blocked at every pixel, 0 to 1: does anything on the way to the light stand higher?"""
    rise = np.tan(np.radians(elevation))
    blocked = np.zeros_like(height)
    side = height.shape[0]
    for step in np.arange(1.0, (height.max() - height.min()) / rise + 1, 1.0):
        move = np.array([[1, 0, -step * np.cos(azimuth)], [0, 1, -step * np.sin(azimuth)]])
        there = cv2.warpAffine(height, move, (side, side), borderMode=cv2.BORDER_REPLICATE)
        np.maximum(blocked, (there - height - step * rise) / (0.6 + softness * step), out=blocked)
    return np.minimum(blocked, 1)


def draw(seed: int, cfg: PillConfig = PillConfig()) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """(image, labels, hidden): an RGB image as bytes, what a person would label, and what nobody labels."""
    rng = np.random.default_rng(seed)
    scene, walls = background(rng, cfg)
    things = not_pills(rng, cfg, walls)
    kind, count = a_kind(rng, cfg), int(rng.integers(cfg.num_pills[0], cfg.num_pills[1] + 1))
    kinds = [kind] * count
    wrong = rng.random() < cfg.wrong_pill_chance
    if wrong:
        kinds[0] = another_kind(rng, cfg, kind)  # the first one always finds a place

    # Poured onto the tray: a few heaps, and some that rolled away.
    heaps = rng.uniform(walls[:2] + 40, walls[2:] - 40, (rng.integers(1, 5), 2))
    centers = heaps[rng.integers(len(heaps), size=count)] + rng.normal(0, rng.uniform(40, 130), (count, 2))
    alone = rng.random(count) < 0.25
    centers[alone] = rng.uniform(walls[:2], walls[2:], (alone.sum(), 2))
    angles = rng.uniform(0, 2 * np.pi, count)
    top = np.arange(count) >= count - round(count * rng.uniform(*cfg.on_top))
    centers[~top] = settle(centers[~top], angles[~top], [k for k, t in zip(kinds, top) if not t], walls,
                           [(o["x"], o["y"], o["radius"]) for o in things])

    for k, thing in enumerate(things):
        draw_round_thing(scene, thing, count + k)
    whole, seen, lies_on = np.zeros(count, int), np.zeros(count, int), np.zeros(count, bool)
    for i in range(count):
        # A pill that finds no place within a few tries is left out: full trays hold fewer large pills.
        for attempt in range(15):
            if top[i] or attempt:
                near = centers[rng.choice(np.flatnonzero(whole))] if whole.any() else rng.uniform(walls[:2], walls[2:])
                centers[i] = near + rng.normal(0, 1.3 * kinds[i].radius, 2)
            x, y = centers[i]
            where, inside, height, color = pill_patch(scene, kinds[i], x, y, angles[i], bool(rng.random() < 0.5))
            on_pills = scene.owner[where][inside] >= 0
            lies_on[i] = on_pills.sum() > 0.05 * len(on_pills)
            color = color + rng.normal(0, 2.5)
            if place(scene, where, inside, height, color, kinds[i], i, whole, seen, walls, cfg):
                break

    azimuth, elevation = rng.uniform(0, 2 * np.pi), rng.uniform(*cfg.light_elevation)
    strength, softness, ambient = rng.uniform(*cfg.shadow_strength), rng.uniform(0.02, 0.35), rng.uniform(0.35, 0.6)
    size = cfg.image_size
    coarse = cv2.resize(scene.height, (size, size), interpolation=cv2.INTER_AREA)
    blocked = cv2.resize(shadows(coarse, azimuth, elevation, softness), scene.height.shape)
    # Less light gets into gaps.
    crowded = np.clip((cv2.GaussianBlur(scene.height, (0, 0), 5 * FINE) - scene.height) / 25, 0, 0.35)
    e = np.radians(elevation)
    light = np.array([np.cos(e) * np.cos(azimuth), np.cos(e) * np.sin(azimuth), np.sin(e)])
    length = np.sqrt((scene.slope ** 2).sum(axis=2) + 1)
    direct = (light[2] - scene.slope[:, :, 0] * light[0] - scene.slope[:, :, 1] * light[1]) / length
    halfway = (light + (0, 0, 1)) / np.linalg.norm(light + (0, 0, 1))
    shine = (halfway[2] - scene.slope[:, :, 0] * halfway[0] - scene.slope[:, :, 1] * halfway[1]) / length
    lit = 1 - strength * blocked
    bright = (ambient + (1 - ambient) * np.clip(direct / light[2], 0, 1.3) * lit) * (1 - crowded)
    image = scene.color * bright[:, :, None] + 150 * (scene.gloss * np.clip(shine, 0, 1) ** 40 * lit)[:, :, None]
    image = cv2.resize(image.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    image = cv2.GaussianBlur(image, (0, 0), 0.6) + rng.normal(0, cfg.noise, image.shape)

    labels, pills = [], []
    for i in sorted(np.flatnonzero(whole).tolist(), key=lambda i: tuple(centers[i][::-1])):  # from top to bottom
        ys, xs = (scene.owner == i).nonzero()
        box = [float(v) / FINE for v in (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)]
        labels.append({"box": box, "center": [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]})
        to_rim = min(*(centers[i] - walls[:2]), *(walls[2:] - centers[i])) - kinds[i].radius
        pills.append({
            "covered": round(1 - len(xs) / float(whole[i]), 3), "in_shadow": round(float(blocked[ys, xs].mean()), 3),
            "to_rim": round(float(to_rim), 1), "on_top": bool(lies_on[i]), "wrong": bool(wrong and i == 0),
        })
    hidden = {
        "seed": seed, "pills": pills, "kind": asdict(kind), "not_pills": things, "tray": [float(v) for v in walls],
        "light": {"direction": float(np.degrees(azimuth)), "elevation": float(elevation),
                  "shadow_strength": float(strength), "softness": float(softness), "ambient": float(ambient)},
    }
    return np.clip(image, 0, 255).round().astype(np.uint8), labels, hidden


def sheet(images: list[np.ndarray], columns: int) -> np.ndarray:
    gap = 8
    rows = []
    for k in range(0, len(images), columns):
        row = [np.pad(im, ((0, gap), (0, gap), (0, 0)), constant_values=255) for im in images[k:k + columns]]
        row += [np.full_like(row[0], 255)] * (columns - len(row))
        rows.append(np.hstack(row))
    return np.vstack(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--seed", type=int, default=0, help="The first image's seed; the others follow")
    p.add_argument("--out", type=Path, default=Path("runs/pills"))
    p.add_argument("--columns", type=int, default=6, help="Images per row of sheet.png")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    made = [draw(args.seed + k) for k in range(args.count)]
    for k, (image, _, _) in enumerate(made):
        cv2.imwrite(str(args.out / f"{k:05d}.png"), image[:, :, ::-1])
    for name, part in (("labels", 1), ("hidden", 2)):
        found = {f"{k:05d}.png": m[part] for k, m in enumerate(made)}
        (args.out / f"{name}.json").write_text(json.dumps(found, indent=1) + "\n")
    cv2.imwrite(str(args.out / "sheet.png"), sheet([m[0] for m in made], args.columns)[:, :, ::-1])
    print(f"wrote {len(made)} images with {sum(len(m[1]) for m in made)} pills to {args.out}")


if __name__ == "__main__":
    main()
