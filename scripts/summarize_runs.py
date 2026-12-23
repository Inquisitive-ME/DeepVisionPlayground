"""Compare finished runs, averaging over seeds.

Reads each run's ``results.json``, groups runs whose config differs only in
``seed``, and prints one row per group with ``mean ± std`` over the seeds, so a
difference between two models can be judged against run-to-run noise.

    python -m scripts.summarize_runs runs/heatmap_*
    python -m scripts.summarize_runs runs/* --metrics single/accuracy,single/median_center_px
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from scripts.sweep_buckets import render_matrix

HEADLINE = {
    "single": ("single/median_center_px", "single/mean_center_px", "single/accuracy"),
    "multi": ("multi/median_matched_center_px", "multi/matched_class_accuracy",
              "multi/cardinality_error", "multi/map_center_loc", "multi/map_center"),
    "segmentation": ("seg/miou", "seg/pixel_acc"),
    "instance_seg": ("instance/mean_iou", "instance/pq", "instance/ap@0.5"),
    "classification": ("classification/accuracy",),
}
HEADLINE["heatmap"] = HEADLINE["single"]
HEADLINE["multi_heatmap"] = HEADLINE["multi"]


def _flat(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        out.update(_flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {prefix + k: v})
    return out


def summarize(results: list[dict[str, Any]], metrics: tuple[str, ...] = ()) -> list[list[str]]:
    """Table rows (header first): one per distinct config, ignoring the seed."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        cfg = {k: v for k, v in _flat(r["config"]).items() if k != "seed"}
        groups.setdefault(json.dumps(cfg, sort_keys=True), []).append(r)
    configs = [json.loads(k) for k in groups]
    # Name each row by the settings that differ between the rows being compared.
    varying = [k for k in configs[0] if len({json.dumps(c.get(k)) for c in configs}) > 1]
    if not metrics:
        tasks = dict.fromkeys(c["task"] for c in configs)
        metrics = tuple(dict.fromkeys(m for t in tasks for m in HEADLINE[t]))

    rows = [[*varying, "params", "seeds", *(m.split("/", 1)[1] for m in metrics)]]
    for cfg, runs in zip(configs, groups.values()):
        cells = [str(cfg.get(k, "—")) for k in varying]
        cells += [f"{runs[0]['n_params']:,}", str(len({r['config']['seed'] for r in runs}))]
        for m in metrics:
            vals = [r["final_metrics"][m] for r in runs if m in r["final_metrics"]]
            if not vals:
                cells.append("—")
            elif len(vals) == 1:
                cells.append(f"{vals[0]:.3f}")
            else:
                cells.append(f"{statistics.mean(vals):.3f} ± {statistics.stdev(vals):.3f}")
        rows.append(cells)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--metrics", default="", help="Comma-separated; default = the task's headline metrics")
    args = p.parse_args()
    paths = [d / "results.json" for d in args.run_dirs if (d / "results.json").exists()]
    if not paths:
        raise SystemExit("no results.json found in the given run dirs")
    results = [json.loads(path.read_text()) for path in paths]
    print(render_matrix(summarize(results, tuple(m for m in args.metrics.split(",") if m))))


if __name__ == "__main__":
    main()
