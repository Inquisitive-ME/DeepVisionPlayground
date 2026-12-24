# 2. How much of the image does a pixel need to see?

**Short answer: about as much as the largest shape.** A model whose output pixels see
only 47 to 63 px is typically 1.4 px off on the smallest shapes but 7.6 px off on the
largest. Letting it see 95 px or more brings that down to 1.2 px, with only 10,000 more
parameters. No change of training settings we tried did the same.

**Watch it happen** (one minute, using the models' real feature maps and outputs):

![Animation: one output pixel is traced back through the network's layers to a 63x63 window of the image. On a large shape the window holds only flat color, so many pixels give the same answer and a whole block lights up. With one more layer the window is 127x127, the edges are in view, and a single point lights up](images/02_how_far_a_model_sees.gif)

![Median center error by shape size for four depths: shallow models fail on shapes larger than what they can see](images/02_depth.png)

## The question

Report 1 left a puzzle: the map model was accurate on small shapes and got steadily worse
on large ones. Why?

Each output pixel of a convolutional network depends on a limited window of the image, its
*receptive field*. In these models the window is set by **depth**, the number of times the
image is halved in size on the way in. If a shape is much larger than the window, a pixel
at its center sees only flat color. It has no edge in view to measure from.

If that is the cause, error should jump just as shapes outgrow the window.

## What was run

The map model from report 1 at 1/4 resolution, with a narrow width (8 channels in the
first layer) and four depths. Everything else was identical: 500 epochs of 1,000 newly
generated images, Adam at 1e-3, three seeds each, scored on the same 2,000 new images per
size group. The window sizes are measured from the network, not estimated.

## Results

Mean and spread over three seeds:

| Median center error (px) | Sees | Parameters | 20-40 px | 40-64 px | 64-96 px | 96-128 px |
|---|---:|---:|---:|---:|---:|---:|
| Depth 3 | 23 px | 14,414 | 2.0 ± 0.1 | 6.3 ± 0.2 | 17.3 ± 1.1 | 31.4 ± 1.4 |
| Depth 4 | 47-63 px | 25,710 | 1.4 ± 0.4 | 1.5 ± 0.4 | 2.8 ± 0.4 | 7.6 ± 0.1 |
| Depth 5 | 95-127 px | 36,030 | 0.9 ± 0.1 | 0.7 ± 0.1 | 0.8 ± 0.1 | 1.2 ± 0.2 |
| Depth 6 | 191-255 px | 46,350 | 1.2 ± 0.3 | 1.0 ± 0.4 | 1.0 ± 0.4 | 1.2 ± 0.4 |

**Could better training have fixed it instead?** We trained a shallow (depth 4) and a deep
(depth 6) model at two widths, with six combinations of learning rate and class-loss
weight each. That is 24 runs, one seed each:

| Error on 96-128 px shapes | Best of 12 | Worst of 12 |
|---|---:|---:|
| Depth 4 (25,710 or 405,414 parameters) | 6.1 px | 9.9 px |
| Depth 6 (46,350 or 733,734 parameters) | 0.6 px | 2.7 px |

The worst deep run beat the best shallow one. Making the shallow model 16 times larger by
widening it did not help either: width adds parameters, but not reach.

## What this shows

- **The failure follows the window.** Depth 3 breaks down above about 40 px, depth 4 above
  about 64 px, and depths 5 and 6 hold up to the largest shapes tested.
- **Some limits cannot be trained away.** Here neither tuning nor extra width made up for
  a window that was too small.
- **Past "enough", more depth did not help.** Depths 5 and 6 are within each other's
  spread between seeds.
- **Being able to locate a shape is not the whole task.** All four depths are still
  unreliable at naming the smallest shapes (94% to 98%), so none of them counts as solved.

## How sure we are

- **It holds on new images.** We scored all 12 models again on 8,000 images generated after
  the work was done. Depths 5 and 6 changed by 0.05 px or less.
- **The shallow models' exact errors on large shapes are not meaningful.** Their output
  there is a flat block of nearly equal values, so tiny rounding differences decide which
  pixel counts as the brightest. On the *same* images, one depth 3 model was 31 px off when
  run on a GPU and 41 px off on a CPU. The table shows GPU numbers. The re-check ran on a
  CPU, where depth 3 gave 40 px instead of 31 and depth 4 gave 7.2 px instead of 7.6.
- The effect of depth on large shapes is far bigger than the spread between seeds, and it
  appears at two widths.
- The tuning comparison is one seed per setting. The gap is wide enough that this should
  not change the conclusion.
- The window is not an absolute wall. The normalization layers average over the whole
  image, which passes along some global information, and may be why shallow models can
  still *name* large shapes.
- Tested on shapes up to 128 px in 256 px images. The right depth depends on the largest
  object, so it would change for other data.

This corrects an earlier note from May, which blamed the large-shape error on predicting
centers from a map. The same kind of map works well once the model can see far enough.

## An exception we found later

This holds for a *map*, where one spot has to know by itself that it is the center.
[Report 1](01_coordinates_vs_heatmap.md) has a network that asks an easier question: is
this cell on the shape? It then averages the positions of all the cells that say yes. Each
of its cells sees only 31 px, and it still finds the center of a 128 px shape to within
0.05 px. It needs its normalization layers for that. They take the whole image into account, so
a cell can know more than its 31 px show. Without them the network is typically 1.2 to 1.5 px
off (one training, in [`data/02_without_normalization.json`](data/02_without_normalization.json)).
But that is so at every size, also for the smallest shapes, which nearly fit into 31 px. So
this run does not show that the wider view is what helps.

So the rule is not "see the whole shape", but "do not ask one spot for something it cannot
see".

## Reproduce it

```bash
python -m scripts.run_training --task heatmap --width 8 --depth 5 --lr 1e-3 --gpu-data \
    --epochs 500 --num-val-images 1000 --seed 1
# repeat with --depth 3, 4 and 6 and --seed 2 and 3, then:
python -m scripts.eval_by_size runs/<each run> --out docs/reports/data/02_depth.json
python -m scripts.make_report_figures
```

The re-check on new images is in
[`data/02_depth_new_images.json`](data/02_depth_new_images.json), and the 24 tuning runs are in [`data/05_training_settings.json`](data/05_training_settings.json).
