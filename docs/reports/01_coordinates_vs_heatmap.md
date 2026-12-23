# 1. What should the network predict: coordinates, or a map?

**Short answer: a map.** With both networks set up and trained as well as we know how, one
that draws a map peaking at the shape's center is off by 0.2 to 0.3 px. One that outputs
the x and y coordinates directly is off by 2.3 to 4.0 px, with 46 times the parameters.

> **Corrected on December 23, 2026.** The first version of this report said coordinates were
> 14 to 18 px off. That coordinate network was badly set up, and much of the gap came from
> that. The answer is still a map.
> [What we got wrong](#what-we-got-wrong) explains it.

![Median center error by shape size, on a log scale: the first coordinate network at 14 to 18 px, the best one at 2 to 4 px, and the best map network below 1 px](images/01_coordinates_vs_heatmap.png)

## The question

There are two natural ways to ask a network where something is:

- **Coordinates.** Squeeze the image down to a list of features and output two numbers,
  x and y. Simple, and the obvious first attempt.
- **A map.** Output a small image that is bright where the center is, and read off the
  brightest point. A second output corrects for the map being coarser than the image.

Both are small convolutional networks written for this project, and both also name the
shape (rectangle, circle or triangle).

**Watch how each one answers** (under two minutes, using the models' real feature maps and outputs):

![Animation: the coordinate network unrolls its last grid of features into a list of 32,768 numbers, mixes it down to 256, and builds x and y as sums that land 8 px off. The map network scales its features back up into a picture whose brightest cell lands 1 px off. Clouds of their misses follow, by shape size: with simple settings the map's lead shrinks to 6.7 against 8.4 px on the largest shapes. With both at their best, it is 0.2 to 0.3 px against 2.3 to 4.0. On a large shape the simple map draws a block, and a deeper one a point](images/01_coordinates_vs_heatmap_explained.gif)

## What was run

One shape per 256 px image, 20 to 128 px in size, randomly placed, colored and rotated.
Each epoch is 1,000 newly generated images. We compared the two twice, with three seeds each:

- **Same simple settings:** 1,000 epochs with Adam at a learning rate of 1e-4.
- **Best settings:** 1,500 epochs at 1e-3, shrinking smoothly to zero by the end. The
  coordinate network also has its hidden layer repaired (see below), and the map network is
  deeper, for reasons [report 2](02_how_far_a_model_sees.md) explains.

Every model was scored on the same 10,000 images per size group, generated after the last
model was trained.

## Results

Median center error in px, mean and spread over three seeds:

| | Parameters | 20-40 px | 40-64 px | 64-96 px | 96-128 px |
|---|---:|---:|---:|---:|---:|
| **Simple settings** |  |  |  |  |  |
| Coordinates, first version | 8,487,589 | 18.3 ± 2.8 | 13.8 ± 0.7 | 13.9 ± 0.7 | 16.5 ± 1.2 |
| Coordinates, normalized | 8,488,069 | 13.5 ± 1.7 | 7.4 ± 0.6 | 5.9 ± 0.4 | 6.5 ± 0.7 |
| Coordinates, normalized, hidden layer repaired | 8,488,581 | 10.6 ± 0.6 | 8.3 ± 0.5 | 8.1 ± 0.5 | 8.4 ± 0.2 |
| Map, 1/4 resolution | 405,414 | 0.7 ± 0.0 | 0.9 ± 0.1 | 2.4 ± 0.1 | 6.7 ± 0.1 |
| Map, 1/2 resolution | 421,862 | 0.6 ± 0.1 | 0.8 ± 0.2 | 1.8 ± 0.3 | 6.0 ± 0.4 |
| Map, full resolution | 438,310 | 0.6 ± 0.1 | 0.7 ± 0.0 | 1.6 ± 0.0 | 5.8 ± 0.2 |
| **Best settings** |  |  |  |  |  |
| Coordinates, normalized | 8,488,069 | 10.8 ± 2.4 | 5.2 ± 0.6 | 3.7 ± 0.3 | 4.4 ± 0.2 |
| **Coordinates, all repairs** | 8,488,581 | **4.0 ± 0.5** | **2.6 ± 0.3** | **2.3 ± 0.2** | **2.4 ± 0.3** |
| **Map, deeper network** | 184,086 | **0.3 ± 0.0** | **0.2 ± 0.0** | **0.2 ± 0.0** | **0.2 ± 0.0** |

Shapes named correctly:

| | Parameters | 20-40 px | 40-64 px | 64-96 px | 96-128 px |
|---|---:|---:|---:|---:|---:|
| **Simple settings** |  |  |  |  |  |
| Coordinates, first version | 8,487,589 | 63.2% ± 3.4 | 82.0% ± 4.9 | 92.4% ± 3.7 | 96.2% ± 3.0 |
| Coordinates, normalized | 8,488,069 | 95.6% ± 1.3 | 99.7% ± 0.1 | 99.8% ± 0.0 | 98.8% ± 1.1 |
| Coordinates, normalized, hidden layer repaired | 8,488,581 | 95.3% ± 1.3 | 99.6% ± 0.3 | 99.7% ± 0.4 | 99.0% ± 1.0 |
| Map, 1/4 resolution | 405,414 | 97.5% ± 0.7 | 99.9% ± 0.1 | 100.0% ± 0.0 | 99.5% ± 0.3 |
| Map, 1/2 resolution | 421,862 | 96.3% ± 0.8 | 99.7% ± 0.1 | 99.3% ± 0.4 | 99.0% ± 0.6 |
| Map, full resolution | 438,310 | 96.0% ± 0.6 | 99.8% ± 0.1 | 98.6% ± 2.2 | 94.8% ± 3.6 |
| **Best settings** |  |  |  |  |  |
| Coordinates, normalized | 8,488,069 | 99.7% ± 0.2 | 100.0% ± 0.0 | 100.0% ± 0.0 | 100.0% ± 0.0 |
| **Coordinates, all repairs** | 8,488,581 | **99.9% ± 0.1** | **100.0% ± 0.0** | **100.0% ± 0.0** | **100.0% ± 0.0** |
| **Map, deeper network** | 184,086 | **100.0% ± 0.0** | **100.0% ± 0.0** | **100.0% ± 0.0** | **100.0% ± 0.0** |

## What this shows

- **A map is more precise at every size once both are at their best**, by 10 to 15 times.
- **The coordinate network was not hopeless, just badly set up.** Three repairs cut its
  error by about 80%, and it now names almost every shape correctly.
- **With the simple settings, the map loses its lead on large shapes.** At 96-128 px
  the normalized coordinate network ties with it. The coordinate network always sees the
  whole image. That map network does not, which is the subject of report 2.
- **Training settings mattered as much as design.** The same coordinate network is 3 to 4
  times as precise with the better training. A later report looks at this.
- **A finer map helps a little.** Going from 1/4 to full resolution takes the 64-96 px
  error from 2.4 to 1.6 px, but does not fix large shapes.

## What we got wrong

The first version compared a map network against a coordinate network with three handicaps:

1. **No normalization layers.** The map network had them and the coordinate network did
   not, so we were comparing two things at once. We found this while making the animation:
   recoloring an image without moving the shape shifted the coordinate answers by 6 to
   11 px, and the map's by 0.1 to 0.2 px.
2. **A hidden layer that shut down.** With normalization added, only 4 to 16 of the 256
   units in its hidden layer still responded to any image. Before training, 252 did.
   Normalizing that layer too kept at least 251 of them responding.
3. **Too little training.** Its error was still falling when training stopped.

No single repair was enough. Fixing the hidden layer without the longer training helped on
small shapes and hurt on larger ones.

We also made much of the coordinate network having 21 times the parameters. Nearly all of
them feed that one hidden layer, and more than half of it was not working in two of the
three original runs, so the comparison said little.

The lesson we took from this: **before saying an approach is bad, check that it was given a
fair chance.**

## How sure we are

- The ranking at the best settings is solid: three seeds each, no overlap between the two
  at any size, on images nobody had looked at.
- The best settings are the best *we found*, not the best possible, for both networks.
- The two best networks differ in depth as well as in how they answer, and the repairs were
  only tried in the combinations shown.
- This is one coordinate design, on simple generated shapes.

## Reproduce it

```bash
# Simple settings
python -m scripts.run_training --task single --encoder simple_gn --gpu-data \
    --epochs 1000 --num-val-images 1000 --seed 1        # add --head-norm for the repaired layer;
                                                        # --encoder simple is the first version
python -m scripts.run_training --task heatmap --gpu-data \
    --epochs 1000 --num-val-images 1000 --seed 1        # --heatmap-stride 2 and 1 for finer maps

# Best settings
python -m scripts.run_training --task single --encoder simple_gn --head-norm --gpu-data \
    --epochs 1500 --lr 1e-3 --lr-decay cosine --num-val-images 1000 --seed 1
python -m scripts.run_training --task heatmap --width 16 --depth 6 --gpu-data \
    --epochs 1500 --lr 1e-3 --lr-decay cosine --num-val-images 1000 --seed 1

# Repeat with --seed 2 and 3, then:
python -m scripts.eval_by_size runs/<each run> --num-images 10000 --test-seed 20261227 \
    --out docs/reports/data/01_coordinates_vs_heatmap.json
python -m scripts.make_report_figures
```
