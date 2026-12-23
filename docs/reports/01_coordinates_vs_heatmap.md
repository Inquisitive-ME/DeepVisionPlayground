# 1. What should the network predict: coordinates, or a map?

**Short answer: a map.** Asked for the center of a shape, a network that draws a map
peaking at the center is off by 0.7 to 6.7 px. One that outputs the x and y coordinates
directly is off by 14 to 18 px, despite having 21 times as many parameters.

**Watch how each one answers** (a minute and a half, using the models' real feature maps and outputs):

![Animation: the coordinate network unrolls its last grid of features into a list of 32,768 numbers, mixes it down to 256, and builds x and y as sums that land 7 px off. The map network scales its features back up into a picture whose brightest cell lands 1 px off. Clouds of all their misses follow, by shape size: the map is far closer on small shapes, and the two tie on the largest](images/01_coordinates_vs_heatmap_explained.gif)

![Median center error by shape size: the map model stays below 7 px, the coordinate model above 13 px](images/01_coordinates_vs_heatmap.png)

## The question

There are two natural ways to ask a network where something is:

- **Coordinates.** Squeeze the image down to a list of features and output two numbers,
  x and y. Simple, and the obvious first attempt.
- **A map.** Output a small image that is bright where the center is, and read off the
  brightest point. A second output corrects for the map being coarser than the image.

Both are small convolutional networks written for this project, and both also name the
shape (rectangle, circle or triangle).

## What was run

One shape per 256 px image, 20 to 128 px in size, randomly placed, colored and rotated.
Each model trained on 1,000 newly generated images per epoch for 1,000 epochs, with three
seeds and the same optimizer and learning rate (Adam, 1e-4). Every model was then scored
on the same 2,000 new images per size group.

## Results

Mean and spread over three seeds:

| Median center error (px) | Parameters | 20-40 px | 40-64 px | 64-96 px | 96-128 px |
|---|---:|---:|---:|---:|---:|
| Coordinates | 8,487,589 | 18.1 ± 2.9 | 14.2 ± 0.8 | 13.8 ± 0.7 | 16.5 ± 1.2 |
| Map, 1/4 resolution | 405,414 | 0.7 ± 0.0 | 1.0 ± 0.1 | 2.5 ± 0.1 | 6.7 ± 0.1 |
| Map, 1/2 resolution | 421,862 | 0.6 ± 0.1 | 0.8 ± 0.2 | 1.8 ± 0.3 | 5.9 ± 0.4 |
| Map, full resolution | 438,310 | 0.7 ± 0.0 | 0.7 ± 0.0 | 1.6 ± 0.0 | 5.9 ± 0.2 |

| Naming the shape correctly | 20-40 px | 40-64 px | 64-96 px | 96-128 px |
|---|---:|---:|---:|---:|
| Coordinates | 62.5% ± 3.8 | 82.5% ± 5.0 | 93.6% ± 3.6 | 96.1% ± 2.6 |
| Map, 1/4 resolution | 97.0% ± 1.4 | 99.9% ± 0.1 | 100.0% ± 0.0 | 99.6% ± 0.4 |
| Map, 1/2 resolution | 96.1% ± 0.7 | 99.8% ± 0.2 | 99.2% ± 0.5 | 99.1% ± 0.5 |
| Map, full resolution | 95.1% ± 1.1 | 99.8% ± 0.1 | 98.7% ± 1.9 | 94.5% ± 3.4 |

## What this shows

- **How the answer is represented mattered more than parameter count.** The gap is far
  larger than the spread between seeds, at every size.
- **A finer map helps a little, not a lot.** Going from 1/4 to full resolution takes the
  64-96 px error from 2.5 to 1.6 px, but does not fix large shapes.
- **No model here solves the task.** All of the map models locate large shapes much less
  accurately, and all are less reliable at naming the smallest shapes than mid-sized
  ones. Report 2 looks at why large shapes fail.

## How sure we are

- The ranking is solid: three seeds each, with no overlap between the two approaches.
- Neither model had its training settings tuned here, so the coordinate model could
  probably be improved. How much settings alone can change is the subject of report 3.
- This is one coordinate design, on simple generated shapes.

## Reproduce it

```bash
python -m scripts.run_training --task single --encoder simple --gpu-data \
    --epochs 1000 --num-val-images 1000 --seed 1
python -m scripts.run_training --task heatmap --heatmap-stride 4 --gpu-data \
    --epochs 1000 --num-val-images 1000 --seed 1
# repeat with --seed 2 and 3, and with --heatmap-stride 2 and 1, then:
python -m scripts.eval_by_size runs/<each run> --out docs/reports/data/01_coordinates_vs_heatmap.json
python -m scripts.make_report_figures
```
