# 12. Are you training on the wrong error?

**Short answer: if one network has two jobs, check how their errors compare before anything else.** Our network named
practically every shape correctly, but its centers were still 3 px off after a normal training. It looked stuck, but it was only
extremely slow: four times the training got it to 1.2 px. A bigger network and other learning rates did not help. Making the center
count more did: from 3.2 to 0.6 px in 500 epochs. The way to find out is to turn one error off. If the other job suddenly gets
better, the two were competing.

*Corrected on December 24, 2026. The first version said that more training does not help. We had only tested 500 more epochs, and that test
could not show it. See [Was it really stuck?](#was-it-really-stuck)*

*Corrected on December 25, 2026. For the center counting 4,096 times from the start, we had one training, and it was a lucky one: 94% of the shapes correct. Two
repeats got 53 and 50%. See [How much should the center count?](#how-much-should-the-center-count)*

![Average center miss of three trainings each. After the first 1,500 epochs 2.8 to 3.5 px. With four times the parameters 2.4 to 2.9. After 500 more epochs with nothing changed 2.8 to 3.5, and with both errors counting 4,096 times 3.1 to 3.5. With only the center counting 4,096 times 0.5 to 0.6 px, and 0.3 px if the name does not count at all, but then the names are guesses](images/12_what_unsticks.png)

## The question

A network that says what something is and where it is learns from two errors, its *losses*, added up. This is called
*multi-task learning*, and how much each loss counts is the *loss weighting*. The network only ever sees the sum. What
happens if one of the two is much larger than the other, and how would you notice?

## What was run

The dense network of [report 1](01_coordinates_vs_heatmap.md), 8,488,581 parameters, trained the first way: squared error on
positions from 0 to 1, plus the usual error for names (cross-entropy). 1,500 epochs of 1,000 new images, one shape per
image. It looked stuck in all three trainings.

- **Unsticking:** we continued each of the three for 500 epochs with one thing changed.
- **Longer, bigger, faster:** the same network with 6,000 epochs from the start, one with four times the parameters, and other
  learning rates.
- **Weighting:** we trained from the start with the center counting 1 to 32,768 times as much.
- **Other error functions:** squared error is one choice among many. We tried six others.

All misses below are averages over 10,000 new images in each of four size groups, 20 to 128 px.

## Results

### Why it looks stuck

At this scale the two errors hardly compare. Being 99% sure of a name, instead of 100%, costs 0.010. A center that is 3 px off
costs 0.00007. It would have to be 36 px off to cost as much as that last percent. Over the first 300 epochs, 98% of the summed
error came from the names. So the network did what it was asked to do.

### Was it really stuck?

No. The center's error is almost nothing, but it is not nothing, so the network keeps learning it, extremely slowly:

![Average center miss over the training. With 1,500 epochs it falls to about 3 px. With 6,000 epochs it is still falling: about 5 px after 1,500, 3 after 3,000 and 1 at the end. After 1,500 epochs and 500 more with the center counting 4,096 times, it is at about 0.6 px](images/12_not_stuck.png)

| The first error, unchanged | Average miss | Named correctly |
|---|---:|---:|
| 1,500 epochs | 2.8 to 3.5 px | 99.96% |
| **6,000 epochs** | **1.0 to 1.3 px** | **100%** |
| Four times the parameters, 1,500 epochs | 2.4 to 2.9 px | 100% |
| Four times the parameters, 6,000 epochs | 1.0 to 1.2 px | 100% |
| Learning rate 3e-4 instead of 1e-3 | 4.0 to 4.3 px | 99.9% |
| Learning rate 3e-3 | 2.9 to 3.3 px | 99.96% |
| Learning rate 1e-2 | 2.9 to 3.4 px | 99.98% |
| Learning rate 1e-3, not shrinking | 4.5 to 6.2 px | 99.4% |

**Why we missed this at first.** We had tested "longer" by training the finished networks for 500 more epochs. That
starts again at the full learning rate, a *warm restart*. It threw them back to 9 to 13 px, and as the rate shrank,
they came back to where they had been. It looked as if nothing had changed. To test whether longer training helps,
train longer from the start.

### What makes it fast

| 500 more epochs with... | Average miss | Named correctly |
|---|---:|---:|
| Nothing changed | 2.8 to 3.5 px | 100.0% |
| Both errors counting 4,096 times | 3.1 to 3.5 px | 100.0% |
| **Only the center counting 4,096 times** | **0.52 to 0.58 px** | **99.9%** |
| The name not counting at all | 0.30 to 0.34 px | 33.4% (guessing) |

- **It is the ratio that counts.** Making both errors larger by the same factor changes nothing.
- **Turning one error off is the test.** It ruins the names, so it is no solution. But it shows within a short training that
  the network could find centers all along.
- **It beats four times the training.** 2,000 epochs in all, and less than half the miss that 6,000 epochs reach without it.

### How much should the center count?

![Two graphs over the weight of the center, from 1 to 32,768. The average miss falls from 3.21 to 0.34 px. The smallest shapes are named correctly in 99.9, 99.9, 99.7 and 96 percent of the cases up to a weight of 512, then in 52 and 35 percent. At 4,096 the three trainings are far apart: 83, 36 and 38 percent](images/12_weighting.png)

Trained like this from the start, the center keeps getting better as it counts more, and from a point on the names pay for it.
Counting 64 times gives 1.2 px with 99.9% of all names right, 512 times gives 1.0 px with 97.5 to 99.8% (three trainings each). So
counting the center more from the start does as much as four times the training.

The same 4,096 times that worked for a network that had already learned the names cost it most of the names when used from the start: 94, 53
and 50% of all shapes in three trainings, and 83, 36 and 38% of the smallest. [Report 3](03_naming_the_shape.md) shows that names are learned late. If the center counts that much, they
do not get learned in time.

### Does the kind of error matter?

Yes. All of these measure the miss in steps of 4 px and count as they are:

| Error for the center | Average miss | All names | Smallest shapes |
|---|---:|---:|---:|
| Squared (MSE, three trainings) | 0.60 px | 65.6% (94, 53, 50) | 52.3% (83, 36, 38) |
| Squared up to 4 px, plain beyond (Huber) | 0.37 px | 99.8% | 99.2% |
| Plain, along x and y (L1, three trainings) | 0.25 px | 99.5% | 98.3% |
| Square root of the miss | 0.25 px | 99.7% | 98.9% |
| **Plain, straight-line distance (Euclidean)** | **0.19 px** | **99.8%** | **99.1%** |
| Logarithm of the miss | 0.30 px | 42.7% | 34.0% |
| Squared and plain, added | 0.28 px | 44.7% | 35.2% |

The gradient of a squared error shrinks when the answer gets close: half the miss, a quarter of the cost. A plain
distance keeps pushing just as hard at half a pixel as at ten. Two of the choices lost the names for good, which is
the same trade as above.

### Can the network learn the weighting by itself?

Partly. [Kendall et al. (2018)](https://arxiv.org/abs/1705.07115) add one number per job that the network learns along
with everything else (*uncertainty weighting*). Trained like this from the start, with the first, badly scaled error,
our network ends 1.5 to 1.8 px off in three trainings, instead of 2.8 to 3.5, and names everything correctly. It ends
up counting the center 5 to 13 times as much. A weight of 64, chosen by hand, gives 1.2 px, and 512 gives 1.0.

Our explanation, not tested: the method gives more weight to an error that has become small. The center's error starts out tiny,
so its weight grows. But when the names are nearly perfect, their error is tiny as well, and their weight grows too.

## What this shows

- **Look at the sizes of the errors, not only at their sum.** A falling sum can hide one job that is hardly learned at all.
- **"Stuck" can mean "slow".** Before you say that a network cannot learn something, train it several times as long from the start.
- **Turn one off.** If the other gets better, they compete. If it does not, the problem is somewhere else, and you can stop
  tuning weights.
- **The scale of an error is a choice.** We had measured positions from 0 to 1, which looked harmless and made the center count
  almost nothing.
- **Known detectors have the same knob.** YOLO lets its box error count 5 times
  ([Redmon et al., 2015](https://arxiv.org/abs/1506.02640)). CenterNet lets the size of its boxes count a tenth, and got worse
  with twice that ([Zhou et al., 2019](https://arxiv.org/abs/1904.07850), Table 5b).
- **For positions, try a plain distance first.** It was better than every weighting of the squared error we tried.

## How sure we are

- **The slow network, longer training, bigger networks, learning rates and the ways out of it:** three trainings each, and they agree
  closely.
- **The weightings and the error functions:** three trainings for every weight, for the squared error and for the plain error along x and y,
  one for the other error functions. With 512, one of the three did clearly worse than the others (1.4 px, 97.5% of the names).
  Differences between neighbors can be chance. With 4,096, the first of the three was far better than the other two, so a single training
  can mislead badly here. The loss of names at the high end shows in all of them.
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

# longer, and other learning rates
python -m scripts.run_training ${BASE/1e-3/3e-3} --epochs 1500 --seed 1
python -m scripts.run_training $BASE --epochs 6000 --seed 1

# from the start: mse_cells is 4,096 times the first error, so --lambda-class 512, 64, 8, 1 and 0.125
# make the center count 8, 64, 512, 4,096 and 32,768 times
python -m scripts.run_training $BASE --epochs 1500 --seed 1 --coord-loss mse_cells --lambda-class 64
# other errors: --coord-loss huber, l1, sqrt, distance, log or mse_cells+l1
# learned weights: --learned-weights on the branch feat/segmentation-lines, not in main yet
```

The numbers are in [`data/12_unstuck.json`](data/12_unstuck.json), [`data/12_error_functions.json`](data/12_error_functions.json),
[`data/12_bigger_network.json`](data/12_bigger_network.json), [`data/12_longer_training.json`](data/12_longer_training.json) and
[`data/12_learned_weights.json`](data/12_learned_weights.json).
