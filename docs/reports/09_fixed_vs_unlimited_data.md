# 9. Does unlimited training data beat a fixed training set?

**Short answer: it beats a small one clearly and a large one not at all.** With the same 1,000 images again and again,
the model names fewer than half of the new shapes correctly (46%, guessing gives 33%). With 3,000 different images it's
94%, with 10,000 99.5%. With 50,000 it does as well as with an endless supply. Doing much worse on new images than on its
own is called *overfitting*.

**The learning rate has to fit the set.** Small sets need a higher one. With one rate for all of them, 3,000 images
seemed almost useless for the names.

**How many images it takes also depends on the network.** The averaging network of
[report 1](01_coordinates_vs_heatmap.md) is typically only 1.0 to 1.4 px off after 100 images, where this one is 11 to
12 px off. But it can hardly name them either (35% to 41%).

**Augmentation stretches a small set a very long way.** Zoomed, turned, moved and recolored at random each time they
were shown, just 100 images were enough to name as many new shapes correctly as with 10,000 plain ones.

> **Corrected on December 29, 2026.** The first version of this report trained every set with the same learning rate,
> 1e-3. That was much too low for the small sets. With 3,000 images it named 46 to 49% of the new shapes correctly,
> with a better rate it's 92 to 95%. So two of its conclusions were wrong: that learning *what* a shape is takes about
> 10,000 images, and that there's an "awkward middle" at 3,000. Now every set has its own learning rate. The old scores
> are in [`data/09_learning_rate_1e-3.json`](data/09_learning_rate_1e-3.json).

![Two graphs against the number of different training images. With 100 images the model is perfect on the images it trained on, but 11 to 12 px off and only guessing names on new ones. New images get much better between 1,000 and 3,000, and from 100,000 images on, the two lines meet](images/09_fixed_vs_unlimited.png)

**Watch it happen** (70 seconds, with the models' real answers at every stage of training). Both trainings are from the
first version, with 1e-3. With its best rate, the one with 1,000 images ends 3 to 6 px off on new images:

![Animation: two trainings of the same small network. One sees the same 1,000 images 500 times each, the other 500,000 different ones. The first finds the centers of its own images to a thousandth of a pixel, but on new images it is 9 to 10 px off and little better than guessing at names. A chart shows its error on new images falling to about 7 px in 20 epochs, then climbing to 9, while the error on its own images goes to zero](images/09_fixed_vs_unlimited_data.gif)

## The question

Our images are generated, so a model can train on a new one every time and never see any of them
twice. Real projects rarely have that. They collect a set of images and go through it many
times. How much does that cost, and how large does the set have to be before it stops mattering?

## What was run

The joined model from [report 7](07_joining_small_models.md) (72,342 parameters), finding and naming one
shape. The versions differ only in how many *different* images they train on, from 100 to unlimited, and in the learning
rate.

Every version is shown exactly the same number of images in total: 500 epochs of 1,000. So with a set of
100, each image comes round 5,000 times, and with a set of 100,000 only 5 times. The learning rate always shrinks to
zero.

**Where the rate starts is chosen for every set size,** on 10,000 separate images. We tried steps of about three (1e-3,
3e-3, 1e-2 and so on) until the best one had a worse one on both sides. Only 20,000, 50,000, 200,000 and 500,000 images
just got 1e-3 and 3e-3. The best rate and those close to it got three trainings each, and the average decided:

| Names right on the separate images | 1e-3 | 3e-3 | 1e-2 | 3e-2 | 1e-1 |
|---|---:|---:|---:|---:|---:|
| 100 images | 35.4% | 35.5% | **36.5%** | 35.1% | |
| 1,000 | 35.6% | 40.3% | 46.2% | **47.3%** | 40.6% |
| 2,000 | 42.8% | | 67.8% | 70.0% | **75.7%** |
| 3,000 | 46.9% | 63.5% | **94.3%** | 94.3% | 59.2% |
| 5,000 | 63.5% | 97.3% | **98.2%** | 98.1% | |
| 10,000 | 97.9% | **99.5%** | 99.2% | | |

(2,000 images also got 3e-1, where nothing works anymore: 34%. With 3,000 and 5,000 images, 1e-2 and 3e-2 are level in the
names, and 1e-2 is closer to the center.)

Each finished model is then tested twice: on images it trained on, and on 10,000 new ones made the
same way, which weren't used to choose the rate.

## Results

Ranges over three trainings:

| Different training images | Each shown | Learning rate | Error on trained images | Error on new images | Names right, trained | Names right, new |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 5,000 times | 1e-2 | 0.00 px | 11.0 to 12.3 px | 100% | 36% to 38% (guessing) |
| 1,000 | 500 times | 3e-2 | 0.05 to 0.43 px | 3.1 to 6.3 px | 88% to 93% | 42% to 51% |
| 2,000 | 250 times | 1e-1 | 0.4 to 2.1 px | 0.9 to 3.3 px | 91% to 96% | 70% to 81% |
| 3,000 | 167 times | 1e-2 | 0.15 to 0.18 px | 0.51 to 0.55 px | 99.2% to 99.7% | 92% to 95% |
| 5,000 | 100 times | 1e-2 | 0.24 to 0.27 px | 0.41 to 0.51 px | 99.8% to 99.9% | 97.9% to 98.7% |
| 10,000 | 50 times | 3e-3 | 0.26 px | 0.35 to 0.37 px | 100% | 99.0% to 99.7% |
| 100,000 | 5 times | 1e-2 | 0.33 to 0.34 px | 0.34 to 0.35 px | 100% | 99.9% to 100% |
| Unlimited | once | 3e-3 | | 0.31 to 0.34 px | | 99.9% to 100% |

### Perfect on paper

The 0.00 px looked like a mistake, so we checked it. The set really holds 100 different images, and the
model recalls most of their centers to less than a thousandth of a pixel. Shown a new one, it can only guess the name.
This is overfitting. If we had tested only on training images, this would have looked like our best model ever.

With a lower rate, 1e-3, the same network of 72,342 parameters even memorizes 1,000 images: 99.7% to 99.8% of the
names and 0.00 px. On new images, it's worse than with its best rate then (35% to 39% of the names and 9 to 11 px). So the
rate that looks best on the training images isn't the best one.

### It stops learning early

![Error on new images during training. With 1,000 images it stops falling after about 20 to 200 epochs, at 3 to 6 px. With 3,000 or more it keeps falling to about half a pixel and less](images/09_learning_then_memorizing.png)

With 1,000 images, the model does start by learning something general: after 20 epochs it finds new shapes to within about
4 to 6 px. Then the error hardly falls any further, while its score on the old ones climbs.

At 1e-3, the error on new images even rose again, by 21% to 32%. We had concluded that more training on too little data
does harm. With the best rate it's 19% in one training and 2% in the two others, so that was mostly the learning rate.
*Early stopping* is meant for this case: end the training when the error on a validation set, images kept out of the
training, starts to rise. With the best rate, it would bring very little here.

### When do more images stop helping?

![Left: error on new images falls from 4.2 px with 1,000 images to 0.33 px with 50,000 and stays there up to 500,000, while the error on the images it trained on rises to meet it. Right: the gap between the two falls roughly along a straight line on log scales](images/09_how_much_data.png)

Eleven set sizes, three trainings each:

| Different images | Error, trained on | Error, new | Names wrong, new |
|---:|---:|---:|---:|
| 1,000 | 0.22 px | 4.2 px | 54% |
| 3,000 | 0.16 px | 0.52 px | 6.0% |
| 5,000 | 0.25 px | 0.45 px | 1.8% |
| 10,000 | 0.26 px | 0.37 px | 0.52% |
| 20,000 | 0.30 px | 0.35 px | 0.21% |
| 50,000 | 0.31 px | 0.33 px | 0.09% |
| 100,000 | 0.34 px | 0.34 px | 0.05% |
| 500,000 | 0.34 px | 0.34 px | 0.05% |

From 50,000 images on, the error on new images stays between 0.33 and 0.34 px. Only the names still improve a little.

**The gap between the two errors, the *generalization gap*, is the part that comes from memorizing.** Once it is
closed, more images of the same kind cannot help, and the remaining error has another cause. Here much of it was
training time (see [below](#how-sure-we-are)). While the gap is open, more images can't take away all of it, because
the error on the trained images rises: at 5,000 images the gap is 0.20 px, and going to 100,000 took off 0.11 px.

**Can you foresee how many images you need?** Train on parts of what you have, and extend the gap as a straight line on
log scales. From 5,000 images on, that's close for the names: the line expects 0.42% wrong names at 10,000, and the truth is
0.52%. At 20,000 it's 0.20% and 0.21%. For the position it's always too low, because it assumes that the error on the
trained images stays the same: from 5,000 images the line expects 0.26 px at 100,000, and the truth is 0.34. From 2,000
images it misses completely, 20% wrong names at 10,000 instead of 0.52%.

### Small shapes need the most data

At 3,000 images, new shapes of 40 px and up are named 92% to 100% correctly, but the smallest only 72% to 83%. At 10,000 it's
99.8% to 100% and 93% to 97%. With 100,000 the smallest reach 98.8% to 99.8%, almost the same as with unlimited images
(99.6% to 99.9%).

### Stretching a small set

The usual remedy for too few images is *augmentation*: change each one at random every time it is shown,
so that the model never sees quite the same picture twice. We trained the smaller sets again, this time
zooming (half to double size), turning, moving and recoloring the images at random. Each time an image was
shown, it had an even chance of being zoomed, of being turned and of being recolored.

![Error and names on new images, with and without augmentation. With it, sets of 100 to 10,000 images all reach about 0.4 to 0.5 px and more than 99% named. Without it, sets below 3,000 fail](images/09_stretching_a_small_set.png)

| Different training images | Error on new images, as they are | With augmentation | Names right, as they are | With augmentation |
|---:|---:|---:|---:|---:|
| 100 | 11.0 to 12.3 px | **0.44 to 0.48 px** | 36% to 38% (guessing) | **99.4% to 99.7%** |
| 1,000 | 3.1 to 6.3 px | **0.42 to 0.45 px** | 42% to 51% | **99.7% to 99.8%** |
| 3,000 | 0.51 to 0.55 px | **0.40 to 0.41 px** | 92% to 95% | **99.7% to 99.9%** |
| 10,000 | **0.35 to 0.37 px** | 0.39 to 0.41 px | 99.0% to 99.7% | **99.9%** |

The size of the set almost stopped mattering. It did not quite replace new images, though. Those still
gave the best positions (0.31 to 0.34 px) and the most reliable names for the smallest shapes: 99.6% to 99.9%, against
98.2% to 99.4% from the 100 augmented images.

**This is close to a best case.** Size, angle, place and color are most of what varies between our images, so
augmentation can produce nearly everything the model will meet. Photographs also differ in ways no simple change can
imitate. Which changes help, and what they cannot do, is the subject of report 10.

## What this shows

- **Choose the learning rate again when the size of your set changes.** Small sets need a higher one here, 1e-2 to 1e-1
  for up to 5,000 images, 3e-3 to 1e-2 above that. One rate for all of them led us to two wrong conclusions.
- **Try augmentation before you collect more images.** For this task, it was worth a hundred times more images for the
  names, and about 50 times more for the position.
- **A fixed set is fine if it is large enough.** For this task, network and training time, that is about 50,000 images.
  Beyond that, new images bought no position error we could measure, and only a few hundredths of a percent in names.
- **Look at the gap before you collect more.** If a model does as well on new images as on its own, more of the same will
  not help. If the gap is large, more will help, but never by the whole gap.
- **A perfect training score means nothing by itself.** Only new images can tell learning from
  memorizing.
- **A small model is no protection against overfitting.** This one has only 72,342 parameters, and it can
  memorize 1,000 images.

## How sure we are

- **The overall pattern:** very sure. From 3,000 images on, the three trainings are close together, and the steps between
  set sizes are larger than the spread.
- **1,000 and 2,000 images:** less sure. The three trainings are 10 and 11 points apart in the names, and the best learning
  rates are close to their neighbors.
- **The curve up to 500,000:** three trainings per point. Every set had the same 500 epochs of 1,000 images, so from
  500,000 on no image would come round twice.
- **100,000 against unlimited:** no difference that we could measure, not even for the smallest shapes.
- **The exact set sizes are for this task and this network.** Three plain shapes on plain backgrounds are about as simple as
  images get. Photographs would need far more.
- **All sets were trained for the same 500 epochs, and that is part of the remaining error.** With 1,500 epochs,
  the same 100,000 images gave 0.23 px on new images instead of 0.34. With 10,000 images it was 0.30 px instead of 0.37,
  and 99.7% of the names instead of 99.5%. Three trainings each, with 3e-3, in
  [`data/09_longer_training.json`](data/09_longer_training.json).
- **The averaging network with 100 images:** 500 epochs like the others, with learning rates from 3e-3 to 1e-1, three
  trainings each. All rates are level. The scores are in
  [`data/09_averaging_network_100_images.json`](data/09_averaging_network_100_images.json).
- **Augmentation:** three trainings per set size, with 1e-2 for 100 images and 3e-3 for the others. For 100 images, 1e-3,
  3e-3 and 1e-2 were tried with three trainings each, for the others 1e-3 and 3e-3. We tried one combination of changes, and
  do not know yet which of them matters most.

## Reproduce it

```bash
python -m scripts.run_training --task heatmap --branches 8x4,8x6 --gpu-data \
    --epochs 500 --lr 3e-2 --lr-decay cosine --num-val-images 1000 \
    --train-set-size 1000 --seed 1
# repeat with the other set sizes and their learning rates from the table, without --train-set-size for unlimited images,
# and with --seed 2 and 3. To choose a rate yourself, score on other images: --test-seed 20271228
python -m scripts.eval_by_size runs/<each run> --num-images 10000 --test-seed 20261230 \
    --memorization --out docs/reports/data/09_fixed_vs_unlimited.json
# the curve: --train-set-size 1000, 2000, 5000 and so on up to 500000, scored to 09_learning_curve.json, then:
python -m scripts.forecast_data docs/reports/data/09_learning_curve.json --params 72342
# the augmented images: add --augment zoom,rotate,color_mix, and score to 09_augmented.json
# longer training: --epochs 1500, scored to 09_longer_training.json
# the averaging network: --task single --encoder simple_gn --coord-head average --coord-loss l1 --train-set-size 100
python -m scripts.export_curves runs/<each run> --every 5 --out docs/reports/data/09_learning_curves.json
python -m scripts.make_report_figures
```
