# Five shapes, five answers

If there is always exactly one shape in the image, dense layers, a soft-argmax and a heatmap are all almost perfect. With one to five shapes, only one of them stays that way. Which one, and why not the others?

This belongs to the video [5 Ways to Find Every Object in an Image](https://youtu.be/nEaWEikZ6wA).

## Run it

[Set it up](../README.md#set-it-up-once) first. Then train all three, about 30 minutes each on an RTX 2080 Super:

```bash
python -m scripts.run_training --config videos/five_ways/dense.yaml        # 256 units look at everything, and give five answers
python -m scripts.run_training --config videos/five_ways/soft_argmax.yaml  # five answers, each one is an average of all positions
python -m scripts.run_training --config videos/five_ways/heatmap.yaml      # every cell says how likely it is that a center is right there
```

Each one gets a folder under `runs/`. Compare them on 2,000 new images. This also saves a picture, `scenes.png`:

```bash
python -m scripts.show_scenes runs/dense_* runs/soft_argmax_* runs/heatmap_*
```

An image only counts as **completely correct** if every shape is found, its center is at most 8 px off, its category is correct, and nothing else is reported.

## What you should see

| Network | Completely correct | With one shape | With five shapes | Parameters |
|---|---:|---:|---:|---:|
| `dense.yaml` | 56% (56, 55, 55) | 95% | 5% | 8.5 million |
| `soft_argmax.yaml` | 77% (78, 76, 77) | 99% | 32% | 99,000 |
| `heatmap.yaml` | **99.7%** (99.8, 99.7, 99.7) | 100% | 99% | 184,000 |

Averages of three trainings (all three in brackets), tested on 2,000 new images that are drawn like the training images: one to five shapes that don't cover each other, 20 to 90 px large, one color each. Your numbers will be a bit different: change `seed:` in a file to see how much.

Why do the dense layers only get 95% with one shape, if they're almost perfect when there is always exactly one? Because this network has to be ready for five.

![All three networks on the same five images](scenes.png)

The same images for all three: dense layers at the top, the soft-argmax in the middle, the heatmap at the bottom. White rings are the true centers, yellow crosses are the answers.

**These aren't the numbers from the video.** There, all three share the same large convolutions, so that only the last part is different: 79%, 77% and 99%. Here, the first two have the smaller ones that you know from the other guides.

## Why

- **Dense layers** have a fixed list of five answers. Nobody tells them which answer is for which shape, so the network splits the image into areas. Where two areas meet, two answers want the same shape, or none does. In this small network, that even happens with a single shape: in every image that is wrong there (64 of 64), it reports the same shape twice. With the larger convolutions from the video, it gets 99% of them correct.
- **A soft-argmax** is an average. If one answer looks at two shapes at once, it ends up between them, where there is nothing.
- **A heatmap** has no list. Every cell only answers for its own small place, and that stays just as easy with five shapes.

## Try it yourself

- **Spare answers.** Set `max_objects: 20` in `dense.yaml`. The answers that aren't needed have to say that there is nothing. In the video, that took the dense layers from 79 to 85%. How much does it help with the smaller convolutions?
- **Take away a rule.** In the training, every shape is paired with one answer. With `conf_match_weight: 0.1`, the surer one of two answers at the same shape keeps it, and the other one learns to say nothing. Set it to `0`, and only the distance and the category count. With `lr: 0.001`, that takes the dense layers from 56 to 49%, and with one shape from 95 to 79%.
- **More shapes.** Set `num_shapes_range: [1, 10]` under `train:` and `val:`, `shape_size_range: [20, 40]`, and `max_objects: 10`. Which network falls apart first?
- **More than it was trained on.** Set `num_shapes_range: [1, 3]` under `train:`, and leave `val:` as it is. Which network can still find four and five?

[Every setting for the images](../../configs/README.md)

## What about YOLO and DETR?

The other two ways from the video aren't in this repository yet. The step from a heatmap to YOLO's grid is small, though: larger cells, and every cell also says how wide and how high the shape is.

## Dig deeper

- [Report 1: how should a network say where something is?](../../docs/reports/01_coordinates_vs_heatmap.md) has the same three ways with one shape.
- [The predictions](../../docs/predictions.md), number 68, were written before the results.
