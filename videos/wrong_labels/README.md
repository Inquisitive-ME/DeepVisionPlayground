# Every label is wrong

We train a network to find the center of a shape, and every single label is wrong. In one training, each center is moved in a random direction, by 10 px on average.
In the other one, by only 8 px, but always to the right. Which of the two networks is better?

This belongs to the video [I Trained a Neural Network on Wrong Labels and It Still Worked](https://youtu.be/Uc6vXUEaa4A).

## Run it

[Set it up](../README.md#set-it-up-once) first. Then train both, about 5 minutes each on an RTX 3090:

```bash
python -m scripts.run_training --config videos/wrong_labels/random.yaml    # every center off by 10 px on average, in any direction
python -m scripts.run_training --config videos/wrong_labels/shifted.yaml   # every center 8 px too far to the right
```

Each one gets a folder under `runs/`. Compare both with the *true* centers of 1,000 new images. This also saves a picture, `predictions.png`:

```bash
python -m scripts.show_predictions runs/random_* runs/shifted_*
```

**No graphics card?** Set `epochs: 100` in both files. Each training then takes about 15 minutes on a fast desktop processor. The
difference is already clear, 1.1 against 8.0 px. Only the shapes need the full length.

## What you should see

| Network | Its labels are off by | It is off by |
|---|---:|---:|
| `random.yaml` | 10 px on average | **0.5 px** |
| `shifted.yaml` | 8 px | **8.0 px** |

Averages of three trainings, 4,000 new images each. Both predict every shape correctly.

![Both networks on the same images](predictions.png)

## Why

The network cannot predict in which direction a label was moved. So the best it can do is the middle of all the labels, and if the noise is random, that is the true
center. If the mistake is always the same, the middle of all the labels is 8 px too far to the right, and nothing in the data tells the network so.

## Try it yourself

- **Would you notice?** Set `center_shift: 8` under `val:` in `shifted.yaml`, too. Now the images you test on have the same mistake, and the network looks perfect: 0.1 px.
- **A fixed set of images.** Add `train_set_size: 10000` to `random.yaml`. The network then sees the same wrong labels again and again. Watch the validation error during the
  training: it gets good, and then worse and worse.
- **Wrong shapes.** Replace `center_jitter: 8` by `wrong_names: 0.2`. One in five shapes is now labeled wrong. How often is the network correct?

[Every setting for the images](../../configs/README.md)

## Dig deeper

- [Report 15: how much do wrong labels hurt?](../../docs/reports/15_wrong_labels.md) also answers when to stop, and when more images help.
- [The predictions](../../docs/predictions.md), numbers 20, 25 and 42, were written before the results.
