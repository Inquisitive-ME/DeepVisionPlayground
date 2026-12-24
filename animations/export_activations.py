"""Save what two trained models compute, layer by layer, for how_far_a_model_sees.py.

    python -m animations.export_activations --shallow runs/<depth 4 run> --deep runs/<depth 5 run>
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

from data.dataset_config import DatasetConfig, build_gpu_loader
from scripts.eval_by_size import TEST_SEED
from scripts.eval_sweep import _load_run

OUT = Path("docs/reports/data/02_activations.npz")
CHANNELS = 6  # channels saved per layer
EDGE_CHANNEL = 1  # a first-layer channel of the shallow model that lights up on edges and is dark on flat color
SMALL, LARGE = 955, 1386  # which of the report's test images to follow, in its smallest and largest size group
NUM_SAMPLES = 32


def test_batches(size: tuple[int, int], count: int, seed: int = TEST_SEED) -> Iterator[tuple[torch.Tensor, np.ndarray]]:
    """The images ``eval_by_size`` tests on for shapes of this size, 100 at a time, with their centers in px."""
    config = DatasetConfig.default_for_task("heatmap").merged({"shape_size_range": size})
    loader = build_gpu_loader(config, batch_size=100, num_images=count, image_size=(256, 256), seed=seed,
                              device=torch.device("cpu"), reseed_each_epoch=True)
    for x, anns in loader:
        yield x, np.array([a[0]["center"] for a in anns]) * 256


def images(size: tuple[int, int], count: int) -> tuple[torch.Tensor, np.ndarray]:
    """The first ``count`` of them, together."""
    pictures, centers = zip(*test_batches(size, count))
    return torch.cat(pictures)[:count], np.concatenate(centers)[:count]


def to_uint8(x: torch.Tensor) -> np.ndarray:
    return (x * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def varied(x: torch.Tensor) -> list[int]:
    """Pick the channels that vary most across the image, skipping near-copies of ones already picked."""
    inner = x[:, 1:-1, 1:-1].flatten(1)  # the padded border would dominate otherwise
    likeness = torch.nan_to_num(torch.corrcoef(inner)).abs()
    order = (inner.std(dim=1) / x.amax().clamp(min=1e-6)).argsort(descending=True).tolist()
    picked: list[int] = []
    for limit in (0.8, 0.95, 1.1):
        for c in order:
            if len(picked) < CHANNELS and c not in picked and all(likeness[c, p] < limit for p in picked):
                picked.append(c)
    return picked


def feature_maps(modules: Any, image: torch.Tensor, keep: list[list[int]]) -> dict[str, np.ndarray]:
    """The ``keep`` channels of every layer, after its ReLU. An empty ``keep`` is filled in."""
    found: dict[str, np.ndarray] = {}
    x, picks = image[None], iter(keep[:])
    for module in modules:
        x = module(x)
        if isinstance(module, torch.nn.ReLU):
            channels = next(picks, None) or varied(x[0])
            found[f"layer{len(found) + 1}"] = x[0, channels].cpu().numpy().astype(np.float16)
            if len(found) > len(keep):
                keep.append(channels)
    return found


@torch.no_grad()
def layers(model: Any, image: torch.Tensor, keep: list[list[int]]) -> dict[str, np.ndarray]:
    """What a map model computes for an image: some of every layer, the output map, and the point read off it."""
    found = feature_maps((*model.encoder, *model.decoder), image, keep)
    out = model(image[None])
    found["heatmap"] = torch.sigmoid(out.heatmap)[0, 0].cpu().numpy().astype(np.float16)
    found["prediction"] = model.decode(out)[0][0].cpu().numpy()
    return found


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shallow", type=Path, required=True)
    p.add_argument("--deep", type=Path, required=True)
    args = p.parse_args()

    samples, sample_centers = images((20, 128), NUM_SAMPLES)
    data: dict[str, Any] = {"samples": to_uint8(samples), "sample_centers": sample_centers}
    keep: dict[str, list[list[int]]] = {"shallow": [], "deep": []}
    for which, size, index, runs in (
        ("large", (96, 128), LARGE, {"shallow": args.shallow, "deep": args.deep}),
        ("small", (20, 40), SMALL, {"shallow": args.shallow}),
    ):
        x, centers = images(size, index + 1)
        data[which], data[f"{which}_center"] = to_uint8(x[index:])[0], centers[index]
        for name, run in runs.items():
            loaded, _, _, device = _load_run(run)
            model: Any = loaded.to(device).eval()
            found = layers(model, x[index].to(device), keep[name])
            data |= {f"{which}_{name}_{k}": v for k, v in found.items()}
            miss = np.linalg.norm(found["prediction"] - centers[index])
            print(f"{which} shape, {name} model: {miss:.1f} px off")
            if which == "small":  # one first-layer channel in full, to show what a convolution does
                edges = model.encoder[:3](x[index:].to(device))[0, EDGE_CHANNEL]
                data["small_edges"] = edges.detach().cpu().numpy().astype(np.float16)
    np.savez_compressed(OUT, **data)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
