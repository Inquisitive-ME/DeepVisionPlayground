# 2. How much of the image does a pixel need to see?

**Short answer: about as much as the largest shape.** A model whose output pixels see
only 47 to 63 px is typically 1.4 px off on the smallest shapes but 7.6 px off on the
largest. Letting it see 95 px or more brings that down to 1.2 px, with only 10,000 more
parameters. No change of training settings we tried did the same.

**Watch it happen** (40 seconds, using the models' real outputs):

![Animation: as a shape outgrows the window one pixel can see, the shallow model lights up a flat block instead of a point; a deeper model sees the edges again](images/02_how_far_a_model_sees.gif)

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

## Reproduce it

```bash
python -m scripts.run_training --task heatmap --width 8 --depth 5 --lr 1e-3 --gpu-data \
    --epochs 500 --num-val-images 1000 --seed 1
# repeat with --depth 3, 4 and 6 and --seed 2 and 3, then:
python -m scripts.eval_by_size runs/<each run> --out docs/reports/data/02_depth.json
python -m scripts.make_report_figures
```

The 24 tuning runs are in [`data/03_training_settings.json`](data/03_training_settings.json).
