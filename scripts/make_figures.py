"""Draw the README figures from the real generator into docs/images/.

    python -m scripts.make_figures

``labels.png``  one scene with every label the generator gives for free.
``knobs.png``   the same kind of scene under each distribution knob.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from data.annotations import ShapeType
from data.dataset_config import DatasetConfig, build_cpu_dataset

INK, MUTED = "#191919", "#666666"
CLASS_COLORS = {ShapeType.RECTANGLE: "#257de0", ShapeType.CIRCLE: "#f47230", ShapeType.TRIANGLE: "#00b894"}
# Different hues from the classes, so an instance color is not read as a class.
INSTANCE_COLORS = ("#6a4ce2", "#ee7fac", "#008a17", "#f2a600")
SCENE = DatasetConfig(
    num_shapes_range=(4, 4), shape_size_range=(50, 110), rotate_shapes=True, max_overlap=0.35,
)
SEED = 27

KNOBS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("baseline", {}),
    ("outlines only", {"shape_outline": "thin"}),
    ("noise", {"add_noise": True}),
    ("blur", {"blur": 4.0}),
    ("textured background", {"background": "texture"}),
    ("no rotation", {"rotate_shapes": False}),
    ("small and crowded", {"num_shapes_range": (14, 14), "shape_size_range": (18, 45)}),
    ("heavy overlap", {"num_shapes_range": (9, 9), "max_overlap": 0.9}),
)


def _sample(cfg: DatasetConfig, seed: int, **labels: bool) -> tuple[Any, ...]:
    ds = build_cpu_dataset(cfg, num_images=1, image_size=(256, 256), seed=seed, transform=None, **labels)
    return ds[0]


def _rgb(hex_color: str) -> tuple[int, ...]:
    return tuple(int(hex_color[i:i + 2], 16) for i in (1, 3, 5))


def _panel(ax: Any, img: Any, title: str) -> None:
    ax.imshow(img, interpolation="nearest")
    ax.set_title(title, fontsize=11, color=INK, loc="left", pad=6)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def draw_labels(out: Path, seed: int = SEED) -> None:
    img, anns = _sample(SCENE, seed)
    semantic = _sample(SCENE, seed, with_masks=True)[2].numpy()
    instances = _sample(SCENE, seed, with_instances=True)[2].numpy()
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.7))
    _panel(axes[0], img, "Generated image")

    _panel(axes[1], img, "Center and class")
    for a in anns:
        axes[1].plot(a.center[0] * 256, a.center[1] * 256, "o", ms=11, mew=2, mec="white",
                     color=CLASS_COLORS[a.shape])

    canvas = np.full((256, 256, 3), 238, np.uint8)
    for shape, color in CLASS_COLORS.items():
        canvas[semantic == shape.value] = _rgb(color)
    _panel(axes[2], canvas, "Semantic mask")

    canvas = np.full((256, 256, 3), 238, np.uint8)
    for i in range(1, instances.max() + 1):
        canvas[instances == i] = _rgb(INSTANCE_COLORS[(i - 1) % len(INSTANCE_COLORS)])
    _panel(axes[3], canvas, "Instance mask (one color per shape)")

    handles = [Line2D([], [], marker="o", ls="", ms=8, color=c, label=s.name.lower())
               for s, c in CLASS_COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10,
               labelcolor=MUTED)
    fig.tight_layout(rect=(0, 0.08, 1, 0.98))
    fig.savefig(out / "labels.png", dpi=110, facecolor="white")
    plt.close(fig)


def draw_knobs(out: Path, seed: int = SEED) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.5))
    for ax, (name, change) in zip(axes.flat, KNOBS):
        _panel(ax, _sample(SCENE.merged(change), seed)[0], name)
    fig.tight_layout()
    fig.savefig(out / "knobs.png", dpi=110, facecolor="white")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("docs/images"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    draw_labels(args.out)
    draw_knobs(args.out)
    print(f"wrote labels.png and knobs.png to {args.out}")


if __name__ == "__main__":
    main()
