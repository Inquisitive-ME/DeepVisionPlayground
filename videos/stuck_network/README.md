# The network that got stuck

It names every shape correctly, but its centers are still 3 px off after a normal training. It looks stuck. Making the center count more in
training fixes most of it.

This belongs to the video [My Neural Network Was Stuck. One Number Fixed It.](https://youtu.be/Ur0dxjAb_Wc).

## Run it

[Set it up](../README.md#set-it-up-once) first. Then train all three versions, about 4 minutes each on an RTX 3090:

```bash
python -m scripts.run_training --config videos/stuck_network/stuck.yaml
python -m scripts.run_training --config videos/stuck_network/fixed.yaml
python -m scripts.run_training --config videos/stuck_network/even_better.yaml
```

Each one gets a folder under `runs/`. Compare them on 1,000 new images. This also saves a picture, `predictions.png`:

```bash
python -m scripts.show_predictions runs/stuck_* runs/fixed_* runs/even_better_*
```

**No graphics card?** Set `epochs: 100` in the files. Each training then takes about 15 minutes on a fast desktop processor, and longer
on a laptop. The centers already show the difference. The names need the full length, which would take hours.

## What you should see

| Network | What changed | Off on average | Shapes correct |
|---|---|---:|---:|
| `stuck.yaml` | | **3.1 px** | 100% |
| `fixed.yaml` | the center counts 512 times as much | **0.9 px** | 99.8% |
| `even_better.yaml` | another error for the center | **0.2 px** | 99.8% |

One training each, with exactly these files. Yours will differ a little.

![The three networks on the same images: above, the cross misses the ring, in the middle, it gets close, below, it hits](predictions.png)

## Why

The network is trained on one number: the error of the center plus the error of the name. In `stuck.yaml`, positions go from 0 to 1,
so a miss of 3 px is about 0.012. Squared and averaged over x and y, that's 0.00007. Next to the error of the name, this is
almost nothing. Almost nothing isn't
nothing, so the network isn't really stuck: it learns the center extremely slowly. With `epochs: 6000`, it gets to about 1 px, like
`fixed.yaml` in a quarter of the time.

- **`fixed.yaml`** keeps the same error and only makes it count more.
- **`even_better.yaml`** doesn't square the miss and measures it in steps of 4 px. The same 3 px then count as 0.4 to 0.5, more than
  5,000 times as much. And without the square, the training pushes just as hard when the center is already close.

## Try it yourself

- **Is it really stuck?** Set `epochs: 6000` in `stuck.yaml`. That takes about 17 minutes on an RTX 3090.
- **Find the balance:** try `lambda_class: 64` or `1` in `fixed.yaml`. When does the center get worse, and when do the names?
- **Repair a finished network:** set `start_from: runs/<the stuck one>` and `epochs: 500` in `fixed.yaml`.

## Dig deeper

- [Report 12: are you training on the wrong error?](../../docs/reports/12_wrong_error.md) has all the experiments, including the
  explanations we got wrong, and how to check your own network for this.
- The errors are in [`utils/coord_loss.py`](../../utils/coord_loss.py).
