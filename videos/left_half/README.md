# Trained on the left, tested everywhere

We train a network on images whose shape is always in the left half. Then we test it on the whole image. Does it still find the
shapes on the right?

This belongs to the video [My Neural Network Only Works on Half the Image](https://youtu.be/epaw307K0N8).

## Run it

[Set it up](../README.md#set-it-up-once) first. Then train two networks on the same images, about 4 minutes each on an RTX 3090:

```bash
python -m scripts.run_training --config videos/left_half/dense.yaml    # with dense layers, the usual way
python -m scripts.run_training --config videos/left_half/grid.yaml     # keeps the grid
```

Each one gets a folder under `runs/`. Compare both networks on 1,000 new images. This also saves a picture, `predictions.png`:

```bash
python -m scripts.show_predictions runs/dense_* runs/grid_*
```

**No graphics card?** Set `epochs: 100` in both files. Each training then takes about 15 minutes on a fast desktop processor, and longer
on a laptop. The centers already show the difference. The names need the full length, which would take hours.

## What you should see

| Network | Off on average, left half | Off on average, right half | Shapes correct |
|---|---:|---:|---:|
| `dense.yaml` | 0.2 px | **29 px** | 82% |
| `grid.yaml` | 0.1 px | **0.1 px** | 100% |

One training each, with exactly these files. Yours will differ a little.

The shapes, too, only go wrong on the right. Over three trainings and 4,000 new images per half, `dense.yaml` names 99.8% of the shapes correctly on the left and
**67% on the right**, `grid.yaml` over 99.9% on both sides.

![Both networks on the same images, sorted from left to right](predictions.png)

## Why

Both networks start with the same small convolutions, which turn the image into a grid of 16 x 16 cells. Then:

- **`dense.yaml`** puts all cells into one long list. A dense layer has its own weights for every cell, and the weights for the cells on
  the right never saw a shape. So it has no idea what to do there.
- **`grid.yaml`** lets every cell vote with the same weights, and knows where each cell is. What it learned on the left also works
  on the right.

## Try it yourself

- **How much of the image is enough?** Change `center_x_range` under `train:` to `[0, 0.8]`.
- **Leave out the middle instead of a side.** Train on `[0, 0.3]`, test on `[0.7, 1]`. How far off is it now?
- **Something else it never saw:** remove `center_x_range` and train with `shape_size_range: [20, 64]`, but test with
  `shape_size_range: [64, 128]`. Which of the two networks is better now? The answer surprised us.

[Every setting for the images](../../configs/README.md)

## Dig deeper

- [Report 1: coordinates or a map?](../../docs/reports/01_coordinates_vs_heatmap.md) compares three designs, also on noise and
  textures.
- [Report 2: how far a model sees](../../docs/reports/02_how_far_a_model_sees.md) explains what a single cell can know.
- The vote is `AveragePosition` in [`models/simple_center_net.py`](../../models/simple_center_net.py), about 30 lines.
