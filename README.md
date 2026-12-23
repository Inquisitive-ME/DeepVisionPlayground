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

**What you ask a network to predict can matter more than its size.** A network that draws
a map peaking at a shape's center finds it to within 0.3 px. One that outputs x and y
directly is 2 to 4 px off, with 46 times the parameters. Our first version made that gap
look far bigger, because the coordinate network was badly set up. The report explains [what
we got wrong](docs/reports/01_coordinates_vs_heatmap.md#what-we-got-wrong).

![Median center error by shape size, on a log scale: the first coordinate network at 14 to 18 px, the best one at 2 to 4 px, and the best map network below 1 px](docs/reports/images/01_coordinates_vs_heatmap.png)

**A model cannot find the middle of something it cannot see across.** Shallow models lost
large shapes however they were trained. Adding one layer of depth cut the error on the
largest shapes from 7.6 to 1.2 px, for 10,000 extra parameters.

![Median center error by shape size for four depths: shallow models fail on shapes larger than what they can see](docs/reports/images/02_depth.png)

**Two small networks trained side by side divided the job between them.** We joined a shallow
and a deep one, expecting them to split small shapes from large. Instead one learned to find
the shape and the other to name it, in nine out of nine trainings, without being told to.
Together they match a single network 2.5 times their size.

![The deep branch alone finds shapes to within 1 px, but names read from it are little better than guesses. The shallow branch alone is 4 to 63 px off, but knows nearly every name](docs/reports/images/07_branch_roles.png)

**Good training was worth more than a bigger model.** A 46,350-parameter network trained well
solves the task in three runs out of three. One four times that size, trained the simple way, never did.

**A model can score perfectly and have learned almost nothing.** Trained on the same 1,000 images over
and over, a 72,342-parameter network recalled nearly every one of them exactly, and could only guess
the names of new shapes. It took about 3,000 different images to learn *where* a shape is and
10,000 to learn *what* it is. From 100,000 on, a fixed set was as good as an endless supply.

**Changing images at random was worth a hundred times more of them.** Zoomed, turned, moved and recolored
each time they were shown, 100 images did as well as 10,000 plain ones.

![Error and names on new images by number of training images. As they are, sets below 10,000 fail. Changed at random, even 100 images nearly solve the task](docs/reports/images/09_stretching_a_small_set.png)

Every number is an average or a count over at least three training runs, scored on images no model
has seen. The full write-ups, one question each, are in the [reports](docs/reports/README.md). More are
in progress, on error functions, several shapes, model size, what the training images look
like, and how established models compare.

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

## How it is built

- **Data** (`data/`): a PIL generator with every option, and a GPU rasterizer that draws
  whole batches with tensor operations.
- **Models** (`models/`): small PyTorch networks written from scratch, plus ResNet encoders
  for comparison.
- **Losses and metrics** (`utils/`): focal heatmap loss, Hungarian matching,
  confidence-integrated average precision, mask AP and Panoptic Quality.
- **Tooling** (`scripts/`): training, sweeps, multi-seed summaries and these figures.
- **Animations** (`animations/`): Manim explainers for the reports.
- **Tests** (`tests/`): the metrics are checked against hand-worked answers. CI runs the
  tests, type checks and lint on every change.

## Read more

- **[Reports](docs/reports/README.md): what was learned, one question at a time**
- [How to run things](docs/how_to_run.md): commands, flags, reading the output, adding a model
- [Reference](docs/reference.md): every task, encoder and metric
- [Study configs](configs/README.md): every setting, with worked examples
- [Instance segmentation design](docs/instance_segmentation_design.md)
- [Lab notebook](claude_project_notes/): dated write-ups of what was tried, including what failed
