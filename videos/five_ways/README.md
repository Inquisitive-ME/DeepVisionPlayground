# Five shapes, five answers

With one shape in the image, dense layers, a soft-argmax and a heatmap are all almost perfect. With up to five shapes, one of them stays that way. Which one, and why not the others?

This belongs to the video 5 Ways to Find an Object in an Image (LINK).

## Run it

[Set it up](../README.md#set-it-up-once) first. Then train all three, about TIME minutes each on an RTX 3090:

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
| `dense.yaml` | | | | |
| `soft_argmax.yaml` | | | | |
| `heatmap.yaml` | | | | |

Averages of three trainings, 2,000 new images each, drawn like the training images: one to five shapes, 20 to 90 px large, one color each.

![All three networks on the same images](scenes.png)

**These aren't the numbers from the video.** There, all three share the same large convolutions, so that only the last part is different: 79%, 77% and 99%. Here, the first two have the smaller ones that you know from the other guides.

## Why

- **Dense layers** have a fixed list of five answers. Nobody tells them which answer is for which shape, so the network splits the image into areas. Where two areas meet, two answers want the same shape, or none does.
- **A soft-argmax** is an average. If one answer looks at two shapes at once, it ends up between them, where there is nothing.
- **A heatmap** has no list. Every cell only answers for its own small place, and that stays just as easy with five shapes.

## Try it yourself

- **Spare answers.** Set `max_objects: 20` in `dense.yaml` or `soft_argmax.yaml`. The answers that aren't needed have to say that there is nothing. In the video, that took the dense layers from 79 to 85%.
- **More shapes.** Set `num_shapes_range: [1, 10]` under `train:` and `val:`, `shape_size_range: [20, 40]`, and `max_objects: 10`. Which network falls apart first?
- **More than it was trained on.** Train with one to three shapes, and test with five. Which network can do that?

[Every setting for the images](../../configs/README.md)

## What about YOLO and DETR?

The other two ways from the video aren't in this repository yet. The step from a heatmap to YOLO's grid is small, though: larger cells, and every cell also says how wide and how high the shape is.

## Dig deeper

- [Report 1: how should a network say where something is?](../../docs/reports/01_coordinates_vs_heatmap.md) has the same three ways with one shape.
- [The predictions](../../docs/predictions.md), number 68, were written before the results.
