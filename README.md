# DeepVision Playground

[![Code Quality](https://github.com/Inquisitive-ME/DeepVisionPlayground/actions/workflows/lint.yml/badge.svg)](https://github.com/Inquisitive-ME/DeepVisionPlayground/actions/workflows/lint.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**What does it take to completely solve a computer-vision task, and how small can the model be?**

Most vision work nudges a benchmark up by a point and adds parameters to get there.
This project goes the other way: take a task simple enough to be fully solvable, find
the smallest network that solves it, and work out which design choices were necessary.

The task is finding, classifying and outlining simple shapes. The images are generated,
so there is unlimited training data, every label is pixel-perfect, and any single
property of the data can be changed on its own to see what breaks.

![One generated scene with its center, class, semantic-mask and instance-mask labels](docs/images/labels.png)

## Findings

<!-- RESULTS: filled from the 3-seed baseline runs -->

## Run it

Tested on Python 3.14. A CUDA GPU is strongly recommended.

```bash
git clone https://github.com/Inquisitive-ME/DeepVisionPlayground && cd DeepVisionPlayground
uv venv --python 3.14 && source .venv/bin/activate   # or: python3.14 -m venv .venv
uv pip install -r requirements.txt

# Find and classify one shape per image
python -m scripts.run_training --task heatmap --gpu-data --epochs 1000 \
    --num-val-images 1000 --seed 1

# Average finished runs over their seeds
python -m scripts.summarize_runs runs/heatmap_*
```

Each run saves its config, metrics, TensorBoard log and trained model under `runs/`.

## Ask your own question

A study trains on one kind of image and tests on another. It is one YAML file, and
`val` inherits everything from `train` except what you change:

```yaml
# Does a model trained only on upright shapes cope with rotated ones?
task: heatmap
gpu_data: true
epochs: 1000
train:
  rotate_shapes: false
val:
  rotate_shapes: true
```

```bash
python -m scripts.run_training --config configs/train_clean_eval_rotated.yaml
```

Every property below can be set separately for training and testing. To test a model you
have already trained, `scripts.eval_sweep` measures it across a range of any one of them.

![A baseline scene, then scenes with outlines, noise, blur, texture, no rotation, crowding and heavy overlap](docs/images/knobs.png)

## What it can do

| Question | `--task` | Scored by |
|---|---|---|
| Where is the shape, and what is it? | `heatmap`, `single` | center error in px, accuracy |
| Where are all the shapes? | `multi_heatmap`, `multi` | average precision (location and class) |
| Which pixels belong to which class? | `segmentation` | mean IoU |
| Which pixels belong to which shape? | `instance_seg` | mask AP, Panoptic Quality |
| What shape is this? | `classification` | accuracy |

`heatmap` and `multi_heatmap` predict a map that peaks at each center. `single` and
`multi` regress coordinates directly and are kept as the comparison.

## Planned: comparison with established models

"Small" only means something next to a yardstick, so the next study puts well-known
models through the same tasks:

| Kind | Models | Question |
|---|---|---|
| Classifiers | MobileNetV3, EfficientNet | How much smaller can a purpose-built classifier be? |
| Detectors | RF-DETR, YOLO, Faster R-CNN, SSDLite | What do general detectors gain or lose on a simple task? |

Every model will get the same training images, the same test sets (including the shifted
ones above) and several seeds. Established models will be run both from scratch and from
pretrained weights, and reported with parameter count and speed next to accuracy.

## How it is built

- **Data** (`data/`): a PIL generator with every option, and a GPU rasterizer that draws
  whole batches with tensor operations.
- **Models** (`models/`): small PyTorch networks written from scratch, plus ResNet encoders
  for comparison.
- **Losses and metrics** (`utils/`): focal heatmap loss, Hungarian matching,
  confidence-integrated average precision, mask AP and Panoptic Quality.
- **Tooling** (`scripts/`): training, sweeps, multi-seed summaries and these figures.
- **Tests** (`tests/`): the metrics are checked against hand-worked answers. CI runs the
  tests, type checks and lint on every change.

## Read more

- [How to run things](docs/how_to_run.md): commands, flags, reading the output, adding a model
- [Reference](docs/reference.md): every task, encoder and metric
- [Study configs](configs/README.md): every setting, with worked examples
- [Instance segmentation design](docs/instance_segmentation_design.md)
- [Lab notebook](claude_project_notes/): dated write-ups of what was tried, including what failed
