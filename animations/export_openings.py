"""Save the pictures that open two of the videos, and what two networks answer to them while they train.

    python -m animations.export_openings --exact runs/<dense, finds the centers> --stuck runs/<dense, stays off>

Both runs must have kept their answers to the same 1,000 pictures, before the first round and after every round, in
shown_answers.pt: a tensor of (rounds + 1, pictures, x, y and names).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from animations.export_activations import feature_maps
from animations.export_keep_the_grid import as_input, draw
from scripts.eval_sweep import _load_run

OUT = Path("docs/reports/data/openings.npz")
SEED = 20261228  # of the pictures the runs were asked about
COUNT = 24
ROUNDS = np.array([0, 1, 2, 3, 5, 8, 12, 18, 27, 40, 60, 90, 130, 190, 280, 400, 600, 850, 1150, 1500])
MARKERS = np.array([(217, 95, 181), (255, 255, 255)])  # drawn over the pictures


def easy_to_see(pictures: np.ndarray, centers: np.ndarray) -> list[int]:
    """Pictures whose shape stands out from the background, and in which the markers do, too."""
    out = []
    for i, (picture, (x, y)) in enumerate(zip(pictures, centers.astype(int))):
        shape, back = picture[y, x].astype(int), picture[[0, -1], [0, -1]].astype(int)
        seen = np.concatenate([shape[None], back])
        if (np.linalg.norm(seen[:, None] - MARKERS, axis=-1).min() > 110
                and np.linalg.norm(shape - back, axis=-1).min() > 130):
            out.append(i)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("exact", "stuck"):
        p.add_argument(f"--{name}", type=Path, required=True)
    args = p.parse_args()
    pictures, centers, kinds = draw(1000, seed=SEED)
    which = easy_to_see(pictures, centers)[:COUNT]
    # the first one is shown large: a large shape near the middle
    size = (pictures[which] != pictures[which][:, :1, :1]).any(axis=-1).mean(axis=(1, 2))
    away = np.linalg.norm(centers[which] - 128, axis=1)
    first = which[int(np.where(size > 0.05, away, np.inf).argmin())]
    which = [first] + [i for i in which if i != first]
    data: dict[str, Any] = {"pictures": pictures[which], "centers": centers[which], "kinds": kinds[which],
                            "rounds": ROUNDS}
    for name in ("exact", "stuck"):
        answers = torch.load(getattr(args, name) / "shown_answers.pt", map_location="cpu").numpy()
        assert answers.shape[:2] == (ROUNDS[-1] + 1, 1000)
        off = np.linalg.norm(answers[:, :, :2] * 256 - centers, axis=2)
        data |= {name: answers[ROUNDS][:, which, :2] * 256, f"{name}_miss": off[ROUNDS].mean(axis=1)}
        model: Any = _load_run(getattr(args, name))[0].cpu().eval()
        with torch.no_grad():  # what the trained model computes for the first picture
            maps = feature_maps(model.features[0], as_input(pictures[which[:1]])[0], [])
        data |= {f"{name}_{k}": v[:4] for k, v in maps.items()}
        print(name, "average miss at rounds", dict(zip(ROUNDS.tolist(), off[ROUNDS].mean(axis=1).round(2).tolist())),
              "names right at the end", (answers[-1, :, 2:].argmax(axis=1) == kinds).mean())
    np.savez_compressed(OUT, **data)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
