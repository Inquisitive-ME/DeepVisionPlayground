# Reference: tasks, encoders and metrics

What each `--task` predicts, which encoders exist, and what every reported
number means. For commands and debugging tips see [how_to_run.md](how_to_run.md);
for study files see [configs/README.md](../configs/README.md).

## How the images are made

Each image is an RGB canvas (default 256×256) drawn from
`data/synthetic_shapes_dataset.ShapeDataset` (CPU+PIL) or, much faster,
`data/gpu_shapes.GpuShapeLoader` (vectorized torch ops on GPU).

Every shape has random:
- type (rectangle / circle / triangle)
- color (any RGB, sampled away from the background)
- size (default 20–90 pixels for multi, 20–128 for single)
- position (uniform over the canvas, with overlap controls)
- rotation (rectangles + triangles, optional)

Backgrounds are random solid colors.

## Tasks (`--task`)

| `--task` | Model | What it predicts | Metric |
|---|---|---|---|
| `single` | `SimpleCenterNet` (FC regression) | One `(cx, cy, class)` per image. Fast but capped by encoder stride. | center px, accuracy |
| `multi` | `CenterPredictor` (FC + slots) | `max_objects` `(cx, cy, conf, class)` slots, Hungarian-matched to GT. | `map_center` AP, matched px |
| `heatmap` | `CenterHeatmapNet` | Per-pixel heatmap + offset + class. Sub-pixel localization via heatmap argmax + offset. | center px, accuracy |
| `multi_heatmap` | `MultiHeatmapNet` | Same as heatmap but with top-K NMS decode for multi-object. | `map_center` AP, matched px |
| `segmentation` | `ShapeSegNet` | Per-pixel class (background + each shape type). Encoder-decoder, argmax decode. | mIoU, per-class IoU, pixel acc |
| `classification` | `ShapeClassifier` | The class of the single shape (no localization). Encoder + linear head. | accuracy |
| `instance_seg` | `InstanceSegNet` | Per-pixel class + a center heatmap; foreground pixels grouped to the nearest detected center → per-shape instances. | matched IoU, recall@IoU |

For heatmaps: `--heatmap-stride 4` is fastest, `1` is exact-pixel. For
segmentation/instance_seg: `--seg-stride 1` is full-resolution (target mIoU→1.0).

```bash
# Semantic segmentation (free pixel-perfect masks; ~400 K params):
python -m scripts.run_training --task segmentation --gpu-data \
    --epochs 500 --batch-size 100 --image-size 256 \
    --num-shapes-min 1 --num-shapes-max 5 --seg-stride 1 --lr 1e-3

# Instance segmentation (separates individual shapes via center grouping):
python -m scripts.run_training --task instance_seg --gpu-data \
    --epochs 500 --batch-size 64 --image-size 128 \
    --num-shapes-min 1 --num-shapes-max 5 --max-objects 8 --seg-stride 2 --lr 2e-3

# Whole-image shape classification (GAP encoder is ideal here):
python -m scripts.run_training --task classification --gpu-data \
    --encoder simple_gn_gap --epochs 200 --image-size 128
```

## Encoders

- `simple_gn` (**default**) / `simple` / `simple_bn`: 4-conv stack, stride 16,
  128 final channels. `simple_gn` uses GroupNorm, which is per-sample and so
  behaves identically in train and eval — the right choice for honest
  distribution-shift studies. `simple_bn` (BatchNorm) and the `resnet*`
  encoders carry running statistics that are frozen at eval, which biases
  predictions on shifted val data; **don't use them for robustness or
  "which component is necessary" comparisons.**
- `heatmap_body`: the convolutions of the heatmap network (width 16, depth 6), down to
  4 x 4 and back up to 64 x 64 cells with 16 channels. For comparing another last part with a heatmap.
- `simple_gn_gap` / `simple_gap` / `simple_bn_gap`: same but global-average-
  pooled. Position-invariant, only useful for classification, not localization.
- `resnet18` / `resnet34`: torchvision backbones, GAP'd. Same caveat.
- `resnet18_spatial` / `resnet34_spatial`: torchvision backbones with the
  AvgPool stripped, ~32 K spatial features.

ResNet runs need `lr=1e-5` (~10× smaller than the simple-encoder default)
to avoid the initial-update overshoot.

## Metrics

Reported per training run via `--task heatmap` and `multi_heatmap`:

- **`mean_center_px`, `median_center_px`**: pixel-distance between predicted
  and true centers.
- **`pearson_cx`, `pearson_cy`**: across all val images, do the predictions
  track the true positions? A model that always predicts (0.5, 0.5)
  scores 0; a perfect model scores 1.
- **`accuracy`** (single) / **`matched_class_accuracy`** (multi): classification
  on the matched / per-image prediction.
- **`recall@T px`** at thresholds {2, 4, 8, 16}: detection rate.
- **`map_center`**: confidence-integrated average precision (area under the
  precision–recall curve, averaged over pixel thresholds and classes). A shape
  counts only if it is located **and** classified correctly; **`map_center_loc`**
  is the same score ignoring class, so the gap between them is classification
  error. Independent of the confidence threshold, so it is comparable across
  model families (e.g. FC multi vs heatmap, whose raw confidence scores live on
  different scales).
- **`by_size/{xs,sm,md,lg}/...`**: same metrics restricted to GT shapes
  in each size bucket.
- **`by_count/{n1,n2,n3-5,...}/...`**: restricted to images with n GTs.

`scripts/sweep_buckets.py runs/<run>` pretty-prints them.

Segmentation (`--task segmentation`) instead reports:

- **`seg/miou`**: mean IoU over the classes present (the "is it solved" number).
- **`seg/iou/<class>`**: per-class IoU, including `background`.
- **`seg/pixel_acc`**: fraction of correctly-classified pixels.

Classification (`--task classification`) reports **`classification/accuracy`**.

Instance segmentation (`--task instance_seg`) reports **`instance/mean_iou`**
(matched-IoU averaged over GT instances), **`instance/recall@{0.5,0.75}`**,
score-ranked **`instance/ap@{0.5,0.75}`** (mask AP), and **`instance/pq`**
(Panoptic Quality).
