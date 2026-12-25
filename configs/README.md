# Study configs

A study config is a self-contained, declarative spec for one run:
run/model scalars at the top level, and the **train** and **val** data
distributions as `DatasetConfig` blocks. `val` inherits every field of
`train` and overrides only what differs — so a distribution-shift study is
just the one knob that changes.

```bash
python -m scripts.run_training --config configs/train_clean_eval_rotated.yaml
```

When `--config` is given it is authoritative (the other CLI flags are
ignored). Any field you omit falls back to the per-task default, so configs
stay short. `task:` can be any of the seven (`single`, `multi`, `heatmap`,
`multi_heatmap`, `segmentation`, `instance_seg`, `classification`).

## Examples here

- `train_clean_eval_rotated.yaml` — train without rotation, validate with it.
- `train_clean_eval_noisy.yaml` — train clean, validate on noisy images.
- `segment_zero_shot.yaml` — semantic segmentation trained on rectangles +
  circles only, then evaluated on a set that also contains triangles (does it
  segment a shape class it never saw? watch `seg/iou/TRIANGLE`).
- `image_variations.yaml` — a whole study: many kinds of images to train on, and many
  to test on. It is expanded into one config per run by `scripts/image_variations.py`.
- `instance_seg.yaml` — instance segmentation (separates individual shapes).

Every `DatasetConfig` knob is settable per distribution:

| key | values | meaning |
|---|---|---|
| `num_shapes_range` | `[min, max]` | shapes per image |
| `shape_size_range` | `[min, max]` | shape size in px (capped at image/2) |
| `shape_types` | `[RECTANGLE, CIRCLE, TRIANGLE]` | which shapes to draw |
| `rotate_shapes` | `true` / `false` | rotate rectangles & triangles |
| `background` | `solid` / `texture` / `random` | background type |
| `shape_outline` | `fill` / `thin` / `thick` / `random` | filled vs outlined (2 px, 6 px, or any width) |
| `outline_chance` | `0.0`–`1.0` | chance that a shape is drawn as `shape_outline` says; the rest are filled |
| `add_noise` | `true` / `false` | additive Gaussian noise |
| `noise_std` | `0`–`255` | strength of `add_noise`, in color levels (default 10) |
| `blur` | `0.0`+ | Gaussian blur radius in px (0 = off) |
| `color_threshold` | `0`–`441` | min RGB distance of a shape's colour from the background |
| `max_color_distance` | `0`–`441` | max RGB distance, for low-contrast images (0 = no limit) |
| `shape_color_range` | `[[lo, hi], [lo, hi], [lo, hi]]` | allowed red, green and blue of shapes |
| `background_color_range` | `[[lo, hi], [lo, hi], [lo, hi]]` | the same for solid backgrounds |
| `max_overlap` | `0.0`–`1.0` | max allowed inter-shape overlap |
| `multicolor_chance` | `0.0`–`1.0` | chance that a shape blends smoothly between four colors, none of them near the background (needs `gpu_data`) |
| `unmarked_cups` | `[min, max]` | cups per image that no label mentions, to learn what is *not* an object (needs `gpu_data`) |
| `largest` | `0.0`–`1.0` | no shape is wider or taller than this share of the image, whatever `shape_size_range` says (needs `gpu_data`) |
| `center_x_range` | `[low, high]` within `0.0`–`1.0` | which part of the image, left to right, shape centers are in (needs `gpu_data`) |
| `turned_ellipses` | `0.0`–`1.0` | chance that an ellipse is turned at random, which `rotate_shapes` does not do (needs `gpu_data`) |
| `color_tells_shape` | `0.0`–`1.0` | chance that the color gives the shape away: reddish rectangles, greenish circles, bluish triangles (needs `gpu_data`) |
| `color_shift` | `0`, `1`, `2` | with `color_tells_shape`: `1` gives every shape the next one's color |
| `center_jitter`, `center_shift` | px | wrong labels on purpose: a random error of the center, or the same one to the right in every image (needs `gpu_data`) |
| `wrong_names` | `0.0`–`1.0` | wrong labels on purpose: chance that a shape is labeled as another one (needs `gpu_data`) |

With `shape_outline: random`, a shape is almost never completely filled (about 1 in 20);
use `outline_chance` to mix in filled ones. Everything works on both the CPU and the GPU
path. Segmentation masks draw the same outline, so they match the image.

## Augmentation

`augment:` (or `--augment`) lists changes to make to the *training* images after they
are drawn, each to a random half of them. Validation images are never changed.

| name | what it does |
|---|---|
| `invert`, `grayscale`, `channel_shuffle`, `color_jitter`, `color_mix` | change the colors |
| `low_contrast`, `blur`, `noise` | make the image harder to see, by a random amount |
| `edges` | keep only the edges, as strokes in two random colors |
| `zoom`, `rotate` | move the shape; its center moves with it (not for segmentation tasks) |
