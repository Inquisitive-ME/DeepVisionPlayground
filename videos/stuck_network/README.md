# The network that got stuck

It names every shape correctly, but its centers are still 3 px off after a normal training. It looks stuck. One line fixes it.

## Run it

[Set it up](../README.md#set-it-up-once) first. Then train both versions, about 4 minutes each on an RTX 3090:

```bash
python -m scripts.run_training --config videos/stuck_network/stuck.yaml
python -m scripts.run_training --config videos/stuck_network/fixed.yaml
```

Each one gets a folder under `runs/`. Compare both networks on 1,000 new images. This also saves a picture, `predictions.png`:

```bash
python -m scripts.show_predictions runs/stuck_* runs/fixed_*
```

**No graphics card?** Set `epochs: 100` in both files. Each training then takes about 15 minutes on a fast desktop processor, and longer
on a laptop. The centers already show the difference. The names need the full length, which would take hours.

## What you should see

| Network | Off on average | Shapes right |
|---|---:|---:|
| `stuck.yaml` | **3.1 px** | 100% |
| `fixed.yaml` | **0.2 px** | 99.8% |

One training each, with exactly these files. Yours will differ a little.

![Both networks on the same images: above, the cross misses the ring, below, it hits](predictions.png)

## Why

The only difference between the two files is the last line:

```yaml
coord_loss: l1            # plain distance instead of squared, in steps of 4 px
```

The network is trained on one number: the error of the center plus the error of the name. In `stuck.yaml`, positions go from 0 to 1,
so a miss of 3 px is about 0.012. Squared, that's 0.00014. Next to the error of the name, this is almost nothing, so the training has
hardly any reason to improve the center. It isn't really stuck, it learns the center extremely slowly: with `epochs: 6000`, it gets to
about 1 px. `l1` doesn't square the miss and measures it in steps of 4 px, so the same 3 px count as
0.75. That's about 5,000 times as much.

## Try it yourself

- **Is it really stuck?** Set `epochs: 6000` in `stuck.yaml`. That takes about 17 minutes on an RTX 3090.
- **Keep the square, but make it count more:** use `coord_loss: mse_cells` in `stuck.yaml`. It's the same error, 4,096 times as large.
  What happens to the names?
- **Find the balance:** add `lambda_class: 64` to that. It makes the name count 64 times as much, too.
- **Repair a finished network:** set `start_from: runs/<the stuck one>`, `coord_loss: l1` and `epochs: 500`.

## Dig deeper

- [Report 12: are you training on the wrong error?](../../docs/reports/12_wrong_error.md) has all the experiments, including the
  explanations we got wrong, and how to check your own network for this.
- The errors are in [`utils/coord_loss.py`](../../utils/coord_loss.py).
