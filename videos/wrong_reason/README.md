# Correct, for the wrong reason

We train a network on images in which the color almost always gives the shape away: reddish rectangles, greenish circles, bluish triangles. It predicts every shape
correctly. But does it look at the shape, or only at the color?

This belongs to the video [My Neural Network Thinks This Circle Is a Triangle](https://youtu.be/RsTfAzQf5PQ).

## Run it

[Set it up](../README.md#set-it-up-once) first. Then train two networks, about 5 minutes each on an RTX 3090:

```bash
python -m scripts.run_training --config videos/wrong_reason/shortcut.yaml    # random colors in 1% of the training images
python -m scripts.run_training --config videos/wrong_reason/fixed.yaml       # random colors in 20%
```

Each one gets a folder under `runs/`. Compare both on 1,000 new images with random colors. This also saves a picture, `predictions.png`:

```bash
python -m scripts.show_predictions runs/shortcut_* runs/fixed_*
```

**No graphics card?** This one needs the full length, which takes hours on a processor. The tutorial [left_half](../left_half/) works without one.

## What you should see

| Network | Images with random colors in the training | Shapes correct, random colors | Shapes correct, the matching colors |
|---|---:|---:|---:|
| `shortcut.yaml` | 1% (15,000) | **43%** | 100% |
| `fixed.yaml` | 20% (300,000) | **99.7%** | 100% |

Averages of three trainings, 4,000 new images each. With three shapes, guessing gets 33%. The centers are off by less than 0.2 px in both, so only the shape goes wrong.

![Both networks on the same images](predictions.png)

## Why

A color is much easier to learn than a shape. If it gives the correct answer in 99 of 100 images, there is hardly any reason left to learn the shape. That is called
*shortcut learning* ([Geirhos et al., 2020](https://arxiv.org/abs/2004.07780)).

The last column is the trap: on images like those of the training, you cannot see any difference between the two.

## Try it yourself

- **See what it goes by.** Set `color_tells_shape: 1` and `color_shift: 1` under `val:`. Now every shape has another one's color.
- **How much is enough?** Try `0.95` and `0.9` under `train:`. With 5%, our three trainings were far apart: 84, 75 and 72%.
- **A shortcut we built by accident.** Our generator turns rectangles and triangles, but no ellipses. Remove both `color_tells_shape` lines and set
  `turned_ellipses: 1` under `val:` only. Then set it under `train:`, too.
- **Is a hollow circle a circle?** Remove both `color_tells_shape` lines and set `shape_outline: thin` under `val:`.

[Every setting for the images](../../configs/README.md)

## Dig deeper

- [Report 3: how does a model name a shape?](../../docs/reports/03_naming_the_shape.md) has all numbers, and why a hollow circle is a triangle.
- [The predictions](../../docs/predictions.md), numbers 18, 24, 52 and 65, were written before the results.
