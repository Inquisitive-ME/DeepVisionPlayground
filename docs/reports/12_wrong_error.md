# 12. Are you training on the wrong error?

**Short answer: if one network has two jobs, check how their errors compare before anything else.** Our network named
practically every shape correctly, but its centers stayed 3 px off. More images, more training and four times the parameters
did not help. Making the center count more in training did: from 3.2 to 0.6 px in 500 epochs. The way to find out is to turn
one error off. If the other job suddenly gets better, the two were competing.

![Average center miss of three trainings each. After the first 1,500 epochs 2.8 to 3.5 px. With four times the parameters 2.4 to 2.9. After 500 more epochs with nothing changed 2.8 to 3.5, and with both errors counting 4,096 times 3.1 to 3.5. With only the center counting 4,096 times 0.5 to 0.6 px, and 0.3 px if the name does not count at all, but then the names are guesses](images/12_what_unsticks.png)

## The question

A network that says what something is and where it is learns from two errors, added up. It only ever sees the sum. What
happens if one of the two is much larger than the other, and how would you notice?

## What was run

The dense network of [report 1](01_coordinates_vs_heatmap.md), 8,488,581 parameters, trained the first way: squared error on
positions from 0 to 1, plus the usual error for names (cross-entropy). 1,500 epochs of 1,000 new images, one shape per
image. It got stuck in all three trainings.

- **Unsticking:** we continued each of the three for 500 epochs with one thing changed.
- **Weighting:** we trained from the start with the center counting 1 to 32,768 times as much.
- **Other error functions:** squared error is one choice among many. We tried six others.

All misses below are averages over 10,000 new images in each of four size groups, 20 to 128 px.

## Results

### Why it is stuck

At this scale the two errors hardly compare. Being 99% sure of a name, instead of 100%, costs 0.010. A center that is 3 px off
costs 0.00007. It would have to be 36 px off to cost as much as that last percent. Over the first 300 epochs, 98% of the summed
error came from the names. So the network did what it was asked to do.

### What gets it unstuck

| 500 more epochs with... | Average miss | Named correctly |
|---|---:|---:|
| Nothing changed | 2.8 to 3.5 px | 100.0% |
| Both errors counting 4,096 times | 3.1 to 3.5 px | 100.0% |
| **Only the center counting 4,096 times** | **0.52 to 0.58 px** | **99.9%** |
| The name not counting at all | 0.30 to 0.34 px | 33.4% (guessing) |

- **It is the ratio that counts.** Making both errors larger by the same factor changes nothing.
- **Turning one error off is the test.** It ruins the names, so it is no solution. But it shows within a short training that
  the network could find centers all along.
- **A bigger network was no way out.** With four times the parameters, trained for 1,500 epochs of its own, the miss was still
  2.4 to 2.9 px.

### How much should the center count?

![Two graphs over the weight of the center, from 1 to 32,768. The average miss falls from 3.21 to 0.31 px. The smallest shapes are named correctly in 99.9, 99.8, 99.9 and 99.1 percent of the cases up to a weight of 512, then in 83 and 35 percent](images/12_weighting.png)

Trained like this from the start, the center keeps getting better as it counts more, and from a point on the names pay for it.
Here 64 and 512 times gave a good balance: 1.1 and 0.8 px, with 99.98% and 99.8% of all names right.

The same 4,096 times that worked for a network that had already learned the names cost it names when used from the start: 83% of the
smallest shapes. [Report 3](03_naming_the_shape.md) shows that names are learned late. If the center counts that much, they
do not get learned in time.

### Does the kind of error matter?

Yes. All of these measure the miss in steps of 4 px and count as they are:

| Error for the center | Average miss | All names | Smallest shapes |
|---|---:|---:|---:|
| Squared | 0.65 px | 94.3% | 83.1% |
| Squared up to 4 px, plain beyond (Huber) | 0.37 px | 99.8% | 99.2% |
| Plain, along x and y (three trainings) | 0.25 px | 99.5% | 98.3% |
| Square root of the miss | 0.25 px | 99.7% | 98.9% |
| **Plain, straight-line distance** | **0.19 px** | **99.8%** | **99.1%** |
| Logarithm of the miss | 0.30 px | 42.7% | 34.0% |
| Squared and plain, added | 0.28 px | 44.7% | 35.2% |

Squared error stops pushing when the answer gets close: half the miss, a quarter of the cost. A plain distance keeps pushing
just as hard at half a pixel as at ten. Two of the choices lost the names for good, which is the same trade as above.

### Can the network learn the weighting by itself?

Partly. [Kendall et al. (2018)](https://arxiv.org/abs/1705.07115) add one number per job that the network learns along with
everything else. Trained like this from the start, with the first, badly scaled error, our network ends 1.5 to 1.8 px off in
three trainings, instead of 2.8 to 3.5, and names everything correctly. It ends up counting the center 5 to 13 times as much. A
weight of 64, chosen by hand, gives 1.1 px, and 512 gives 0.8.

Our explanation, not tested: the method gives more weight to an error that has become small. The center's error starts out tiny,
so its weight grows. But when the names are nearly perfect, their error is tiny as well, and their weight grows too.

## What this shows

- **Look at the sizes of the errors, not only at their sum.** A falling sum can hide one job that is not learned at all.
- **Turn one off.** If the other gets better, they compete. If it does not, the problem is somewhere else, and you can stop
  tuning weights.
- **The scale of an error is a choice.** We had measured positions from 0 to 1, which looked harmless and made the center count
  almost nothing.
- **Known detectors have the same knob.** YOLO lets its box error count 5 times
  ([Redmon et al., 2015](https://arxiv.org/abs/1506.02640)). CenterNet lets the size of its boxes count a tenth, and got worse
  with twice that ([Zhou et al., 2019](https://arxiv.org/abs/1904.07850), Table 5b).
- **For positions, try a plain distance first.** It was better than every weighting of the squared error we tried.

## How sure we are

- **The stuck network and the ways out of it:** three trainings each, and they agree closely.
- **The weightings and the error functions:** one training each, except for the first weighting and the plain error along x and y.
  Differences between neighbors can be chance. The loss of names at the high end is far larger than any spread we have seen.
- **One network, one task, clean images.** The best weighting depends on the scale of both errors, so the numbers will not
  carry over to another network. The test will.
- **Learned weights:** three trainings, with the plain form of the method only.
- **Counting more has a price in noise,** see [report 1](01_coordinates_vs_heatmap.md): there the names suffer more.

## Reproduce it

```bash
BASE="--task single --encoder simple_gn --head-norm --lr 1e-3 --lr-decay cosine --gpu-data --num-val-images 1000"
python -m scripts.run_training $BASE --epochs 1500 --seed 1                             # stuck; also seed 2 and 3

# 500 more epochs: nothing changed, center x4096, both x4096, name off
python -m scripts.run_training $BASE --epochs 500 --seed 11 --start-from runs/<stuck>
python -m scripts.run_training $BASE --epochs 500 --seed 11 --start-from runs/<stuck> --coord-loss mse_cells
python -m scripts.run_training $BASE --epochs 500 --seed 11 --start-from runs/<stuck> --coord-loss mse_cells --lambda-class 4096
python -m scripts.run_training $BASE --epochs 500 --seed 11 --start-from runs/<stuck> --lambda-class 0

# from the start: mse_cells is 4,096 times the first error, so --lambda-class 512, 64, 8, 1 and 0.125
# make the center count 8, 64, 512, 4,096 and 32,768 times
python -m scripts.run_training $BASE --epochs 1500 --seed 1 --coord-loss mse_cells --lambda-class 64
# other errors: --coord-loss huber, l1, sqrt, distance, log or mse_cells+l1
# learned weights: --learned-weights on the branch feat/segmentation-lines, not in main yet
```

The numbers are in [`data/12_unstuck.json`](data/12_unstuck.json), [`data/12_error_functions.json`](data/12_error_functions.json),
[`data/12_bigger_network.json`](data/12_bigger_network.json) and [`data/12_learned_weights.json`](data/12_learned_weights.json).
