# 5. How much of "a better model" is just better training settings?

**Short answer: a lot. Here it was worth more than four times the parameters.** Trained three times longer, with
learning rate decay, the same 184,086-parameter network went from solving the task in none of three runs to all three,
with its error cut by more than 60%. A network a quarter of that size, trained this way, beats it easily when it is
trained the simple way.

**Longer training helped most, but it was not enough alone.** It also took the less obvious setting: *learning rate
decay*, which shrinks the learning rate towards the end. Without it, one model went from naming 99.9% of shapes
correctly to 46% in a single epoch, after more than 1,000 epochs of training.

![Accuracy and error during training for three seeds. With a steady learning rate, accuracy keeps dropping suddenly, even after 1,400 epochs. With a shrinking one the drops stop after about 760 epochs and the error keeps falling smoothly](images/05_steady_vs_shrinking.png)

## The question

When one model beats another, is it the better design or just the better trained one? If training
settings move results as much as design does, every comparison in these reports has to give both
sides the same care. [Report 1](01_coordinates_vs_heatmap.md) is an example of what happens
otherwise: we had to correct it.

## What was run

The map network from report 1, finding and naming one shape in a 256 px image. Each epoch is 1,000
newly generated images, and the optimizer is Adam. Two studies:

1. **How long, and how to finish.** 500 or 1,500 epochs, with a learning rate that stays at 1e-3 or shrinks smoothly
   from 1e-3 to zero (cosine decay). Three seeds each, scored on 10,000 new images per size group.
2. **Learning rate and class weight.** Four network sizes, each with three learning rates and two
   weights on the naming part of the loss. That is 24 runs of 500 epochs, one seed each, scored on
   2,000 images per size group.

## Results

### How long, and how to finish

The same network every time (16 wide, depth 6, 184,086 parameters):

| | Solved | Median error by shape size, 20-40 to 96-128 px | Smallest shapes named correctly |
|---|:---:|---:|---:|
| 500 epochs, steady | 0 of 3 | 0.71 / 0.60 / 0.56 / 0.64 px | 97.6% to 98.6% |
| 500 epochs, shrinking | 0 of 3 | 0.54 / 0.41 / 0.38 / 0.50 px | 97.8% to 98.9% |
| 1,500 epochs, steady | 1 of 3 | 0.43 / 0.35 / 0.33 / 0.37 px | 97.2% to 99.9% |
| **1,500 epochs, shrinking** | **3 of 3** | **0.26 / 0.20 / 0.19 / 0.25 px** | **99.9% to 100%** |

("Solved": a median error of 2 px or less and at least 99% named correctly, in every size group.)

Three times more epochs cut the error by 39% to 52%, and shrinking the learning rate by 22% to 41%,
depending on the size of the shape and on the other setting. Only both together solved the task every time.

Compare that with changing the size of the network:

| | Parameters | Median error by shape size | Solved |
|---|---:|---:|:---:|
| Bigger network, simplest training | 184,086 | 0.71 / 0.60 / 0.56 / 0.64 px | 0 of 3 |
| **Smaller network, best training** | **46,350** | **0.40 / 0.31 / 0.30 / 0.37 px** | **3 of 3** |

### Why a shrinking learning rate helps

The learning rate is how big a step the network takes after each batch. Big steps are good for
learning quickly, but a network that keeps taking them never settles. The graph at the top shows
what that looks like. Counting only the last 1,000 epochs, when the models have long learned the
task, and testing on 1,000 images after every epoch:

| | Epochs below 99% named correctly | Worst epoch | Last time below 99% |
|---|---:|---:|---:|
| Steady | 23 to 28 of 1,000 | 44%, 96%, 46% | epoch 1,439 to 1,490 |
| Shrinking | 2 or 3 of 1,000 | 94%, 96%, 98% | epoch 576 to 759 |

After the worst drops it took about five epochs to get back to 99%. So a steady-rate model is almost
always fine, but whether it is fine *at the moment training stops* is down to luck. We think that is
what decided the "1 of 3" above.

**It needs enough epochs, though.** With only 500, the 46,350-parameter network did *worse* with a
shrinking rate: it named 41% to 97% of the smallest shapes, against 93% to 97% with a steady one. Small
networks learn names late ([report 7](07_joining_small_models.md) has the timings), and by then the
learning rate was already running out.

### Learning rate and class weight

- **1e-3 was the best or close to it for every network.** At 3e-3 the largest network (733,734
  parameters) did badly, naming only 51% to 78% of shapes. At 3e-4 the two
  narrow ones were clearly less precise.
- **Weighting the name five times more is not a win.** It named more of the smallest shapes
  correctly in 10 of 12 comparisons, but made the center error worse in 11 of 12. With three trainings each and
  a shrinking rate, the center error was still worse and the better names were gone
  ([report 3](03_naming_the_shape.md)).
- **No setting fixed a network that was too shallow.** All 12 shallow runs were 6 to 10 px off on the
  largest shapes. [Report 2](02_how_far_a_model_sees.md) explains why.

## What this shows

- **Tune before comparing.** Differences between our designs are often smaller than the difference
  good training makes to one design.
- **Judge a model by more than its last epoch,** or make sure the last epoch is a calm one. Three
  seeds are not enough protection if each of them stops at a random moment.
- **But training cannot fix everything.** A network that cannot see a whole shape stays wrong about it.

Published work points the same way. For example, the authors of
[ResNet-RS](https://arxiv.org/abs/2103.07579) credit improved training methods, not design, with
about three quarters of the gain they got from an older network.

## The recipe we use now

1. Adam with a learning rate of 1e-3 and cosine decay to zero.
2. 1,500 epochs of 1,000 new images when the question is "can it solve this?"
3. Equal weight on finding and naming.
4. Three seeds, scored on images nobody has looked at.

## How sure we are

- **Longer training plus a shrinking rate helps:** very sure. The three seeds do not overlap with any
  of the other recipes in center error, at any size.
- **The "bad epochs" pattern:** clear in all three steady-rate runs of this network. The joined model of
  report 7 has it too, but less often: 4 to 10 bad epochs in 1,000 instead of 23 to 28.
- **Learning rate and class weight:** one seed each and a steady rate, so single results there may
  themselves be a bad epoch. The 51% above may be one. We trust the pattern across runs, not any one
  number.
- We tried one way of shrinking the rate. Averaging the weights over the last epochs (*stochastic weight averaging*),
  or keeping the epoch that does best on a validation set, might work as well. We have not tested them.
- The recipe is the best we found for these small networks and this task, not a general rule.

## Reproduce it

```bash
python -m scripts.run_training --task heatmap --width 16 --depth 6 --gpu-data \
    --epochs 1500 --lr 1e-3 --lr-decay cosine --num-val-images 1000 --seed 1
# repeat with --epochs 500, without --lr-decay, and with --seed 2 and 3, then:
python -m scripts.eval_by_size runs/<each run> --num-images 10000 --test-seed 20261228 \
    --out docs/reports/data/07_joined_models.json
python -m scripts.export_curves runs/<each 1,500-epoch run> --every 1 \
    --out docs/reports/data/05_learning_curves.json
python -m scripts.make_report_figures
```

The scores are in [`data/07_joined_models.json`](data/07_joined_models.json), shared with
[report 7](07_joining_small_models.md). The 24 tuning runs are in
[`data/05_training_settings.json`](data/05_training_settings.json) (add `--lr` and
`--lambda-class` to repeat them).
